import io
import os
import sys
import math
import json
import base64
import warnings
from typing import List, Tuple, Dict, Optional

import numpy as np
import pandas as pd

import streamlit as st

# Chemistry
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors, rdMolDescriptors, MACCSkeys
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator
from rdkit.Chem import rdMolDescriptors as rdd
# rdMolStandardize import varies by RDKit version; handle both
try:
    from rdkit.Chem.MolStandardize import rdMolStandardize as _ms
except Exception:
    try:
        from rdkit.Chem import rdMolStandardize as _ms
    except Exception:
        _ms = None

# ML
from sklearn.model_selection import train_test_split, StratifiedKFold, KFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    r2_score, mean_squared_error,
    accuracy_score, balanced_accuracy_score, matthews_corrcoef
)
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.svm import SVC, SVR
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.model_selection import GridSearchCV

# Optional models
try:
    from xgboost import XGBClassifier, XGBRegressor
    HAS_XGB = True
except Exception:
    HAS_XGB = False

try:
    from catboost import CatBoostClassifier, CatBoostRegressor
    HAS_CAT = True
except Exception:
    HAS_CAT = False

# Optional descriptors
try:
    from mordredcommunity import Calculator, descriptors as mordred_descriptors
    HAS_MORDRED = True
except Exception:
    try:
        from mordred import Calculator, descriptors as mordred_descriptors
        HAS_MORDRED = True
    except Exception:
        HAS_MORDRED = False

warnings.filterwarnings("ignore")


def set_page_config() -> None:
    st.set_page_config(page_title="QSAR/QSPR Builder", layout="wide")
    st.session_state.setdefault("RANDOM_STATE", 42)
    # Initialize session state for model results
    st.session_state.setdefault("model_trained", False)
    st.session_state.setdefault("cv_results", None)
    st.session_state.setdefault("fitted_models", None)
    st.session_state.setdefault("holdout_metrics", None)
    st.session_state.setdefault("ext_metrics_all", None)
    st.session_state.setdefault("ext_metrics_ad", None)
    st.session_state.setdefault("is_classification", None)
    st.session_state.setdefault("X_train", None)
    st.session_state.setdefault("y_train", None)
    st.session_state.setdefault("X_test", None)
    st.session_state.setdefault("y_test", None)
    st.session_state.setdefault("tr_idx", None)
    st.session_state.setdefault("te_idx", None)
    st.session_state.setdefault("desc_opts", None)


def read_sdf(file_bytes: bytes) -> pd.DataFrame:
    suppl = Chem.ForwardSDMolSupplier(io.BytesIO(file_bytes))
    smiles_list = []
    props_list = []
    for mol in suppl:
        if mol is None:
            continue
        smiles = Chem.MolToSmiles(mol)
        smiles_list.append(smiles)
        props = mol.GetPropsAsDict()
        # Remove any SMILES-like keys to avoid duplicate column names
        for k in list(props.keys()):
            if str(k).strip().upper() in {"SMILES", "CANONICAL_SMILES", "SMI", "SMI"}:
                props.pop(k, None)
        props_list.append(props)
    df_props = pd.DataFrame(props_list) if props_list else pd.DataFrame()
    if not df_props.empty:
        # Ensure no 'SMILES' duplicate and make property names explicit
        cols_renamed = {}
        for c in df_props.columns:
            if str(c).strip().upper() in {"SMILES", "CANONICAL_SMILES", "SMI"}:
                cols_renamed[c] = f"PROP_{c}"
        if cols_renamed:
            df_props = df_props.rename(columns=cols_renamed)
        # Prefix to avoid collisions with descriptor names later
        df_props = df_props.add_prefix("PROP_")
    df = pd.DataFrame({"SMILES": smiles_list})
    if not df_props.empty:
        df = pd.concat([df, df_props], axis=1)
    return df


def get_series_column(df: pd.DataFrame, col_name: str) -> pd.Series:
    # Handles duplicate column names where df[col_name] returns a DataFrame
    col = df[col_name]
    if isinstance(col, pd.DataFrame):
        return col.iloc[:, 0]
    return col


def standardize_mol(mol: Optional[Chem.Mol]) -> Optional[Chem.Mol]:
    if mol is None:
        return None
    try:
        # Clean up, remove salts/mixtures, neutralize, canonical tautomer
        if _ms is not None:
            clean = _ms.Cleanup(mol)
            # Disconnect metals, normalize, reionize
            clean = _ms.MetalDisconnector().Disconnect(clean)
            clean = _ms.Normalize(clean)
            clean = _ms.Reionize(clean)
            # Largest fragment
            lfc = _ms.LargestFragmentChooser()
            clean = lfc.choose(clean)
            # Uncharger
            uncharger = _ms.Uncharger()
            clean = uncharger.uncharge(clean)
            # Tautomer canonicalization
            te = _ms.TautomerEnumerator()
            clean = te.Canonicalize(clean)
        else:
            # Fallback: basic sanitize only if MolStandardize is unavailable
            clean = Chem.RemoveHs(mol)
        Chem.SanitizeMol(clean)
        return clean
    except Exception:
        return None


def smiles_to_mol(smiles: str) -> Optional[Chem.Mol]:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return standardize_mol(mol)


def compute_selected_descriptors(mols: List[Optional[Chem.Mol]], options: Dict[str, bool]) -> pd.DataFrame:
    fps_arrays = []
    col_names: List[str] = []

    def add_bits(name: str, bitvect_list: List[Optional[Chem.Mol]], compute_fn, n_bits: int):
        nonlocal fps_arrays, col_names
        bit_matrix = []
        for mol in mols:
            if mol is None:
                bit_matrix.append([np.nan] * n_bits)
            else:
                bv = compute_fn(mol)
                arr = np.zeros((n_bits,), dtype=int)
                Chem.DataStructs.ConvertToNumpyArray(bv, arr)
                bit_matrix.append(arr.tolist())
        fps_arrays.append(pd.DataFrame(bit_matrix, columns=[f"{name}_{i}" for i in range(n_bits)]))

    # Morgan/ECFP
    if options.get("ECFP2", False):
        gen = GetMorganGenerator(radius=1, fpSize=1024)
        add_bits("ECFP2", mols, lambda m: gen.GetFingerprint(m), 1024)
    if options.get("ECFP4", False):
        gen = GetMorganGenerator(radius=2, fpSize=1024)
        add_bits("ECFP4", mols, lambda m: gen.GetFingerprint(m), 1024)
    if options.get("ECFP6", False):
        gen = GetMorganGenerator(radius=3, fpSize=1024)
        add_bits("ECFP6", mols, lambda m: gen.GetFingerprint(m), 1024)

    # MACCS (166 bits)
    if options.get("MACCS", False):
        add_bits("MACCS", mols, lambda m: MACCSkeys.GenMACCSKeys(m), 167)

    # Avalon (if available via rdkit RDKFingerprint? using AvalonPy is optional; fallback RdkitFP)
    if options.get("Avalon", False):
        try:
            from rdkit.Chem import Avalon
            from rdkit.Avalon import pyAvalonTools
            add_bits("Avalon", mols, lambda m: pyAvalonTools.GetAvalonFP(m, nBits=1024), 1024)
        except Exception:
            # Fallback: RDKit topological FP (similar spirit)
            add_bits("TopoFP", mols, lambda m: Chem.RDKFingerprint(m, fpSize=1024), 1024)

    # AtomPairs
    if options.get("AtomPairs", False):
        add_bits("AtomPairs", mols, lambda m: rdd.GetHashedAtomPairFingerprintAsBitVect(m, nBits=2048), 2048)

    # Topological-Count fingerprint (use RDKit AtomPair/TopoTorsion counts hashed)
    if options.get("TopologicalCount", False):
        add_bits("TopoTorsion", mols, lambda m: rdd.GetHashedTopologicalTorsionFingerprintAsBitVect(m, nBits=2048), 2048)

    # RDKit2D descriptors
    frames: List[pd.DataFrame] = []
    if options.get("RDKit2D", False):
        rdkit2d = []
        rdkit_cols = [d[0] for d in Descriptors._descList]
        for mol in mols:
            if mol is None:
                rdkit2d.append([np.nan] * len(rdkit_cols))
            else:
                vals = []
                for _, fn in Descriptors._descList:
                    try:
                        vals.append(fn(mol))
                    except Exception:
                        vals.append(np.nan)
                rdkit2d.append(vals)
        frames.append(pd.DataFrame(rdkit2d, columns=[f"RDKit2D_{c}" for c in rdkit_cols]))

    # EState indices
    if options.get("EState", False):
        estate_vals = []
        for mol in mols:
            if mol is None:
                estate_vals.append([np.nan, np.nan])
            else:
                try:
                    estate = rdMolDescriptors.CalcEStateIndices(mol)
                    estate_sum = float(np.nansum(estate)) if len(estate) else np.nan
                    estate_mean = float(np.nanmean(estate)) if len(estate) else np.nan
                    estate_vals.append([estate_sum, estate_mean])
                except Exception:
                    estate_vals.append([np.nan, np.nan])
        frames.append(pd.DataFrame(estate_vals, columns=["EState_sum", "EState_mean"]))

    # Mordred (optional; can be heavy)
    if options.get("Mordred", False):
        if HAS_MORDRED:
            try:
                calc = Calculator(mordred_descriptors, ignore_3D=True)
                mordred_rows = []
                columns = None
                for mol in mols:
                    if mol is None:
                        if columns is None:
                            # compute once on methane as placeholder to get columns
                            columns = [str(d) for d in calc.columns]
                        mordred_rows.append([np.nan] * len(columns))
                    else:
                        try:
                            vals = calc(mol)
                            # Convert Result object to dict
                            if hasattr(vals, 'to_dict'):
                                vals_dict = vals.to_dict()
                            else:
                                # If it's a Result object, convert it properly
                                vals_dict = {str(k): v for k, v in vals.items()}
                            
                            if columns is None:
                                columns = [str(c) for c in vals_dict.keys()]
                            mordred_rows.append([vals_dict.get(k) for k in columns])
                        except Exception as e:
                            if columns is None:
                                columns = [str(d) for d in calc.columns]
                            mordred_rows.append([np.nan] * len(columns))
                if columns and mordred_rows:
                    frames.append(pd.DataFrame(mordred_rows, columns=[f"Mordred_{c}" for c in columns]))
            except Exception as e:
                st.warning(f"Mordred descriptors failed: {e}")
        else:
            st.warning("Mordred is not installed. Please install it with: pip install mordredcommunity")

    # Combine FPS and frames
    if fps_arrays:
        frames = fps_arrays + frames
    
    if not frames:
        return pd.DataFrame()
    
    df = pd.concat(frames, axis=1)
    # Drop columns with all NaNs
    df = df.dropna(axis=1, how="all")
    
    # Fill remaining NaN values with 0 for machine learning compatibility
    df = df.fillna(0)
    
    return df


def generate_scaffolds(smiles_list: List[str]) -> List[str]:
    scaffs = []
    for smi in smiles_list:
        try:
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                scaffs.append("")
                continue
            scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=mol)
            scaffs.append(scaf)
        except Exception:
            scaffs.append("")
    return scaffs


def split_dataset(df: pd.DataFrame, y: pd.Series, smiles: List[str], split_mode: str, is_classification: bool, test_size: float, random_state: int) -> Tuple[pd.Index, pd.Index]:
    if split_mode == "Random":
        stratify = y if is_classification else None
        tr_idx, te_idx = train_test_split(df.index, test_size=test_size, random_state=random_state, stratify=stratify)
        return tr_idx, te_idx
    if split_mode == "Stratified" and is_classification:
        tr_idx, te_idx = train_test_split(df.index, test_size=test_size, random_state=random_state, stratify=y)
        return tr_idx, te_idx
    if split_mode == "Scaffold":
        scaffolds = generate_scaffolds(smiles)
        scaf_to_indices: Dict[str, List[int]] = {}
        for i, sc in enumerate(scaffolds):
            scaf_to_indices.setdefault(sc, []).append(i)
        # Sort scaffolds by frequency
        scafs_sorted = sorted(scaf_to_indices.items(), key=lambda x: len(x[1]), reverse=True)
        train_indices: List[int] = []
        test_indices: List[int] = []
        n_total = len(df)
        target_train = int((1 - test_size) * n_total)
        for scaf, idxs in scafs_sorted:
            if len(train_indices) < target_train:
                train_indices.extend(idxs)
            else:
                test_indices.extend(idxs)
        return pd.Index(train_indices), pd.Index(test_indices)
    # Fallback
    tr_idx, te_idx = train_test_split(df.index, test_size=test_size, random_state=random_state)
    return tr_idx, te_idx


def get_models_from_ui(is_classification: bool, selected: List[str], fixed_params: Dict[str, Dict]) -> Dict[str, object]:
    models: Dict[str, object] = {}
    for name in selected:
        params = fixed_params.get(name, {})
        if name == "RandomForest":
            if is_classification:
                models[name] = RandomForestClassifier(random_state=0, n_jobs=-1, **params)
            else:
                models[name] = RandomForestRegressor(random_state=0, n_jobs=-1, **params)
        elif name == "SVM":
            if is_classification:
                models[name] = SVC(kernel="rbf", probability=True, random_state=0, **params)
            else:
                models[name] = SVR(kernel="rbf", **params)
        elif name == "MLP":
            if is_classification:
                models[name] = MLPClassifier(max_iter=300, random_state=0, **params)
            else:
                models[name] = MLPRegressor(max_iter=400, random_state=0, **params)
        elif name == "XGBoost" and HAS_XGB:
            if is_classification:
                models[name] = XGBClassifier(tree_method="hist", random_state=0, n_jobs=-1, **params)
            else:
                models[name] = XGBRegressor(tree_method="hist", random_state=0, n_jobs=-1, **params)
        elif name == "CatBoost" and HAS_CAT:
            if is_classification:
                models[name] = CatBoostClassifier(loss_function="Logloss", verbose=False, random_seed=0, **params)
            else:
                models[name] = CatBoostRegressor(loss_function="RMSE", verbose=False, random_seed=0, **params)
    return models


def get_param_distributions_from_ui(name: str, search_spaces: Dict[str, Dict]) -> Dict[str, List]:
    return search_spaces.get(name, {})


def cross_validate_models(X: np.ndarray, y: np.ndarray, is_classification: bool, random_state: int, models: Dict[str, object], search_spaces: Dict[str, Dict], device: str, cpu_jobs: int, gpu_count: int) -> Tuple[pd.DataFrame, Dict[str, object]]:
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state) if is_classification else KFold(n_splits=5, shuffle=True, random_state=random_state)
    results = []
    fitted_models = {}

    progress = st.progress(0, text="Training models with CV and grid search...")
    total = max(1, len(models))
    for idx, (name, model) in enumerate(models.items(), start=1):
        # Scale for certain models
        if name in ("SVM", "MLP"):
            pipe = Pipeline([("scaler", StandardScaler(with_mean=False) if X.ndim == 2 and np.any(np.isnan(X)) else StandardScaler()), ("model", model)])
        else:
            pipe = Pipeline([("model", model)])

        # Configure CPU/GPU
        if name == "RandomForest":
            if hasattr(pipe.named_steps["model"], "n_jobs"):
                pipe.named_steps["model"].set_params(n_jobs=cpu_jobs)
        if name == "XGBoost" and HAS_XGB:
            if device == "GPU":
                pipe.named_steps["model"].set_params(tree_method="hist", device="cuda")
            else:
                pipe.named_steps["model"].set_params(tree_method="hist", n_jobs=cpu_jobs)
        if name == "CatBoost" and HAS_CAT:
            if device == "GPU":
                pipe.named_steps["model"].set_params(task_type="GPU", devices=list(range(gpu_count)))
            else:
                pipe.named_steps["model"].set_params(task_type="CPU")

        params = {f"model__{k}": v for k, v in get_param_distributions_from_ui(name, search_spaces).items()}
        search = GridSearchCV(pipe, params if params else {}, cv=cv, scoring=("accuracy" if is_classification else "r2"), n_jobs=cpu_jobs, refit=True, verbose=0)
        search.fit(X, y)

        # Get CV metrics - use the same pipeline structure but train fresh on each fold
        oof_pred = []
        oof_true = []
        for tr, va in cv.split(X, y if is_classification else None):
            # Create a fresh copy of the model for each fold
            if name == "RandomForest":
                if is_classification:
                    fresh_model = RandomForestClassifier(random_state=0, n_jobs=cpu_jobs)
                else:
                    fresh_model = RandomForestRegressor(random_state=0, n_jobs=cpu_jobs)
            elif name == "SVM":
                if is_classification:
                    fresh_model = SVC(kernel="rbf", probability=True, random_state=0)
                else:
                    fresh_model = SVR(kernel="rbf")
            elif name == "MLP":
                if is_classification:
                    fresh_model = MLPClassifier(max_iter=300, random_state=0)
                else:
                    fresh_model = MLPRegressor(max_iter=400, random_state=0)
            elif name == "XGBoost" and HAS_XGB:
                if is_classification:
                    fresh_model = XGBClassifier(tree_method="hist", random_state=0, n_jobs=cpu_jobs)
                else:
                    fresh_model = XGBRegressor(tree_method="hist", random_state=0, n_jobs=cpu_jobs)
                if device == "GPU":
                    fresh_model.set_params(device="cuda")
            elif name == "CatBoost" and HAS_CAT:
                if is_classification:
                    fresh_model = CatBoostClassifier(loss_function="Logloss", verbose=False, random_seed=0)
                else:
                    fresh_model = CatBoostRegressor(loss_function="RMSE", verbose=False, random_seed=0)
                if device == "GPU":
                    fresh_model.set_params(task_type="GPU", devices=list(range(gpu_count)))
                else:
                    fresh_model.set_params(task_type="CPU")
            
            # Create pipeline with fresh model
            if name in ("SVM", "MLP"):
                model_cv = Pipeline([("scaler", StandardScaler(with_mean=False) if X.ndim == 2 and np.any(np.isnan(X)) else StandardScaler()), ("model", fresh_model)])
            else:
                model_cv = Pipeline([("model", fresh_model)])
            
            # Train on training fold only
            model_cv.fit(X[tr], y[tr])
            pred = model_cv.predict(X[va])
            oof_pred.append(pred)
            oof_true.append(y[va])
        y_true = np.concatenate(oof_true)
        y_pred = np.concatenate(oof_pred)
        if is_classification:
            acc = accuracy_score(y_true, y_pred)
            ba = balanced_accuracy_score(y_true, y_pred)
            mcc = matthews_corrcoef(y_true, y_pred)
            results.append({"Model": name, "CV_ACC": acc, "CV_BA": ba, "CV_MCC": mcc})
        else:
            r2 = r2_score(y_true, y_pred)
            rmse = math.sqrt(mean_squared_error(y_true, y_pred))
            results.append({"Model": name, "CV_Q2": r2, "CV_RMSE": rmse})

        fitted_models[name] = search.best_estimator_

        progress.progress(min(100, int(idx / total * 100)), text=f"Finished {name} ({idx}/{total})")

    return pd.DataFrame(results).sort_values(by=list(results[0].keys())[1], ascending=False), fitted_models


def ad_dc_threshold(train_X: np.ndarray, test_X: np.ndarray, Z: float = 0.5) -> Tuple[np.ndarray, float, float, float]:
    # Compute Dc = Z * sigma + y_bar, where y_bar and sigma are mean and std of
    # nearest-neighbor Euclidean distances among training samples; assign test as in-AD if d(test, NN_train) <= Dc
    from sklearn.neighbors import NearestNeighbors
    from sklearn.impute import SimpleImputer
    
    # Handle NaN values by filling them with 0
    imputer = SimpleImputer(strategy='constant', fill_value=0)
    train_X_clean = imputer.fit_transform(train_X)
    test_X_clean = imputer.transform(test_X)
    
    # distances to nearest neighbor in train (exclude self with n_neighbors=2 and take index 1)
    nn_train = NearestNeighbors(n_neighbors=min(2, len(train_X_clean)), metric="euclidean").fit(train_X_clean)
    d_train, _ = nn_train.kneighbors(train_X_clean)
    if d_train.shape[1] == 1:
        nn_dists = d_train[:, 0]
    else:
        nn_dists = d_train[:, 1]
    y_bar = float(np.mean(nn_dists))
    sigma = float(np.std(nn_dists, ddof=0))
    Dc = Z * sigma + y_bar
    # distances from test to nearest neighbor in train
    nn_test = NearestNeighbors(n_neighbors=1, metric="euclidean").fit(train_X_clean)
    d_test, _ = nn_test.kneighbors(test_X_clean)
    d_test = d_test[:, 0]
    in_ad = d_test <= Dc
    return in_ad, Dc, y_bar, sigma


def display_saved_results():
    """Display saved model results from session state"""
    if not st.session_state.get("model_trained", False):
        return
    
    st.success("✅ Model training completed! Results are displayed below.")
    
    # Display CV results
    if st.session_state.get("cv_results") is not None:
        st.subheader("Model training with 5-fold CV and grid search")
        st.dataframe(st.session_state.cv_results.reset_index(drop=True))
        
        # Model selection
        cv_results = st.session_state.cv_results
        is_classification = st.session_state.get("is_classification", False)
        sort_col = "CV_ACC" if is_classification else "CV_Q2"
        top_models = cv_results.sort_values(by=sort_col, ascending=False).head(3)["Model"].tolist()
        st.write(f"Top models: {', '.join(top_models)}")
        
        chosen_model_name = st.selectbox("Model to use for prediction/export", 
                                       options=top_models if top_models else list(st.session_state.fitted_models.keys()),
                                       key="saved_model_selection")
        
        # Save model controls
        if chosen_model_name in st.session_state.fitted_models:
            col1, col2 = st.columns([2, 1])
            with col1:
                default_fname = f"model_{chosen_model_name}.joblib"
                filename = st.text_input("Save selected model as", value=default_fname, key="saved_save_model_name", 
                                       help="Enter full path: /path/to/directory/model_name.joblib")
            with col2:
                save_clicked = st.button("Save model", key="saved_save_model_btn")
            
            if save_clicked:
                try:
                    import joblib
                    import os
                    # Create directory if it doesn't exist
                    save_dir = os.path.dirname(filename) if os.path.dirname(filename) else "."
                    os.makedirs(save_dir, exist_ok=True)
                    
                    # Save the model
                    joblib.dump(st.session_state.fitted_models[chosen_model_name], filename)
                    st.success(f"✅ Model saved to: {os.path.abspath(filename)}")
                    
                    # Show file info
                    file_size = os.path.getsize(filename) / (1024 * 1024)  # MB
                    st.info(f"File size: {file_size:.2f} MB")
                    
                except Exception as e:
                    st.error(f"❌ Failed to save model: {e}")
                    st.error(f"Please check the file path and permissions.")
    
    # Display internal holdout metrics if available (when enabled and no external test)
    if st.session_state.get("holdout_metrics") is not None and st.session_state.get("enable_internal_split", False):
        st.subheader("Internal hold-out evaluation")
        st.dataframe(st.session_state.holdout_metrics)
    
    # Display external test metrics if available
    if st.session_state.get("ext_metrics_all") is not None and st.session_state.get("ext_metrics_ad") is not None:
        st.subheader("External test set evaluation")
        
        # Display results for all molecules
        st.subheader("Метрики для всех молекул тестового набора")
        st.dataframe(st.session_state.ext_metrics_all)
        
        # Display results for AD molecules only
        st.subheader("Метрики для молекул в области применения (AD)")
        st.dataframe(st.session_state.ext_metrics_ad)


# Removed alternative AD methods per user request (Tanimoto and PCA-based)


def build_app() -> None:
    set_page_config()
    st.title("QSAR/QSPR Model Builder")

    with st.sidebar:
        st.header("1. Data Upload")
        train_file = st.file_uploader("Upload training set (CSV or SDF)", type=["csv", "sdf"])
        # Dynamic target selection based on uploaded file
        target_name = None
        if train_file is not None:
            try:
                if train_file.name.lower().endswith(".csv"):
                    df_cols_preview = list(pd.read_csv(train_file, nrows=1).columns)
                    # Heuristic smiles detection
                    smiles_like = {"SMILES", "CANONICAL_SMILES", "SMI", "Smi", "smi"}
                    target_options = [c for c in df_cols_preview if c not in smiles_like]
                else:
                    df_preview = read_sdf(train_file.getvalue())
                    target_options = [c for c in df_preview.columns if c != "SMILES"]
                if target_options:
                    target_name = st.selectbox("Target column", options=target_options)
                else:
                    target_name = st.text_input("Target column (no candidates found)")
            except Exception:
                target_name = st.text_input("Target column (failed to parse preview)")
        else:
            target_name = st.text_input("Target column (for CSV/SDF)")

        task_type = st.selectbox("Task type", ["Auto", "Classification", "Regression"], index=0)
        test_file = st.file_uploader("Optional: test set (CSV or SDF)", type=["csv", "sdf"], key="test")
        # Dynamic target selection for test set
        test_target_name = None
        if test_file is not None:
            try:
                if test_file.name.lower().endswith(".csv"):
                    test_cols_preview = list(pd.read_csv(test_file, nrows=1).columns)
                    smiles_like = {"SMILES", "CANONICAL_SMILES", "SMI", "Smi", "smi"}
                    test_target_options = [c for c in test_cols_preview if c not in smiles_like]
                else:
                    df_test_preview = read_sdf(test_file.getvalue())
                    test_target_options = [c for c in df_test_preview.columns if c != "SMILES"]
                if test_target_options:
                    test_target_name = st.selectbox("Target column in test (optional)", options=["<none>"] + test_target_options)
                    if test_target_name == "<none>":
                        test_target_name = ""
                else:
                    test_target_name = st.text_input("Target column in test (optional) - no candidates found")
            except Exception:
                test_target_name = st.text_input("Target column in test (optional) - failed to parse preview")
        else:
            test_target_name = st.text_input("Target column in test (optional)")

        # Prediction dataset uploader moved to post-training stage

        st.header("2. Descriptors")
        desc_opts = {
            "ECFP2": st.checkbox("ECFP2", value=True),
            "ECFP4": st.checkbox("ECFP4", value=True),
            "ECFP6": st.checkbox("ECFP6", value=False),
            "MACCS": st.checkbox("MACCS", value=False),
            "Avalon": st.checkbox("Avalon/TopoFP", value=False),
            "AtomPairs": st.checkbox("AtomPairs", value=False),
            "TopologicalCount": st.checkbox("Topological-Count (TopoTorsion)", value=False),
            "RDKit2D": st.checkbox("RDKit2D", value=True),
            "EState": st.checkbox("EState", value=True),
            "Mordred": st.checkbox("Mordred (optional, heavy)", value=False)
        }

        st.header("3. Split & Training")
        enable_internal_split = st.checkbox("Enable internal hold-out evaluation", value=False, 
                                          help="If enabled, will split data for internal testing. If disabled, will use all data for training.")
        
        split_mode = None
        test_size = None
        if enable_internal_split:
            split_mode = st.selectbox("Split mode", ["Random", "Stratified", "Scaffold"], index=0)
            test_size = st.slider("Test size", 0.1, 0.4, 0.2, 0.05)
        
        # Compute device
        st.header("4. Compute Device")
        device = st.radio("Device", options=["CPU", "GPU"], index=0)
        cpu_jobs = 1
        gpu_count = 1
        if device == "CPU":
            cpu_jobs = st.slider("CPU threads (n_jobs)", 1, 16, 4)
        else:
            gpu_count = st.slider("Number of GPUs", 1, 4, 1)

        st.header("5. Models & Hyperparameters")
        model_choices_all = ["RandomForest", "SVM", "MLP"] + (["XGBoost"] if HAS_XGB else []) + (["CatBoost"] if HAS_CAT else [])
        selected_models = st.multiselect("Select models", options=model_choices_all, default=[m for m in model_choices_all if m in ("RandomForest", "SVM")])

        fixed_params: Dict[str, Dict] = {}
        search_spaces: Dict[str, Dict] = {}

        if "RandomForest" in selected_models:
            st.subheader("RandomForest settings")
            rf_ne_min, rf_ne_max = st.slider("RF n_estimators range", 100, 1200, (300, 800), 50)
            rf_md_none = st.checkbox("Allow max_depth=None", value=True)
            rf_md_min, rf_md_max = st.slider("RF max_depth range", 2, 30, (6, 20), 2)
            fixed_params["RandomForest"] = {"n_estimators": rf_ne_max, "max_depth": None if rf_md_none else rf_md_max}
            ne_vals = sorted(set([rf_ne_min, (rf_ne_min+rf_ne_max)//2, rf_ne_max]))
            md_vals = ([None] if rf_md_none else []) + sorted(set([rf_md_min, (rf_md_min+rf_md_max)//2, rf_md_max]))
            search_spaces["RandomForest"] = {"n_estimators": ne_vals, "max_depth": md_vals}

        if "SVM" in selected_models:
            st.subheader("SVM settings")
            C_min, C_max = st.select_slider("SVM C range", options=[0.01, 0.1, 0.5, 1.0, 3.0, 10.0, 30.0, 100.0], value=(0.1, 10.0))
            g_min, g_max = st.select_slider("SVM gamma range", options=[1e-4, 1e-3, 1e-2, 1e-1, "scale"], value=(1e-3, 1e-1))
            fixed_params["SVM"] = {}
            C_vals = sorted(set([C_min, (C_min+C_max)/2, C_max]))
            gamma_vals = ["scale"] if ("scale" in (g_min, g_max)) else sorted(set([g_min, (g_min+g_max)/2, g_max]))
            search_spaces["SVM"] = {"C": C_vals, "gamma": gamma_vals}

        if "MLP" in selected_models:
            st.subheader("MLP settings")
            hidden = st.selectbox("MLP hidden layers", options=["512,256", "256,128", "128,64"], index=1)
            alpha_min, alpha_max = st.select_slider("MLP alpha range", options=[1e-6, 1e-5, 1e-4, 1e-3, 1e-2], value=(1e-5, 1e-3))
            hidden_tuple = tuple(int(x) for x in hidden.split(","))
            fixed_params["MLP"] = {"hidden_layer_sizes": hidden_tuple}
            alpha_vals = sorted(set([alpha_min, (alpha_min+alpha_max)/2, alpha_max]))
            search_spaces["MLP"] = {"hidden_layer_sizes": [(512, 256), (256, 128), (128, 64)], "alpha": alpha_vals}

        if HAS_XGB and "XGBoost" in selected_models:
            st.subheader("XGBoost settings")
            xgb_ne_min, xgb_ne_max = st.slider("XGB n_estimators range", 200, 1200, (400, 800), 50)
            xgb_depth_min, xgb_depth_max = st.slider("XGB max_depth range", 3, 12, (4, 8))
            xgb_lr_min, xgb_lr_max = st.select_slider("XGB learning_rate range", options=[0.01, 0.03, 0.05, 0.1, 0.2], value=(0.03, 0.1))
            fixed_params["XGBoost"] = {}
            search_spaces["XGBoost"] = {
                "n_estimators": sorted(set([xgb_ne_min, (xgb_ne_min+xgb_ne_max)//2, xgb_ne_max])),
                "max_depth": sorted(set([xgb_depth_min, (xgb_depth_min+xgb_depth_max)//2, xgb_depth_max])),
                "learning_rate": sorted(set([xgb_lr_min, (xgb_lr_min+xgb_lr_max)/2, xgb_lr_max])),
                "subsample": [0.7, 0.85],
                "colsample_bytree": [0.7, 0.85]
            }

        if HAS_CAT and "CatBoost" in selected_models:
            st.subheader("CatBoost settings")
            cat_iter_min, cat_iter_max = st.slider("CatBoost iterations range", 200, 1500, (500, 900), 50)
            cat_depth_min, cat_depth_max = st.slider("CatBoost depth range", 4, 10, (4, 8))
            cat_lr_min, cat_lr_max = st.select_slider("CatBoost learning_rate range", options=[0.01, 0.03, 0.05, 0.1], value=(0.03, 0.1))
            fixed_params["CatBoost"] = {}
            search_spaces["CatBoost"] = {
                "iterations": sorted(set([cat_iter_min, (cat_iter_min+cat_iter_max)//2, cat_iter_max])),
                "depth": sorted(set([cat_depth_min, (cat_depth_min+cat_depth_max)//2, cat_depth_max])),
                "learning_rate": sorted(set([cat_lr_min, (cat_lr_min+cat_lr_max)/2, cat_lr_max]))
            }

        run_button = st.button("Run")
        
        # Add a button to clear results
        clear_button = False
        if st.session_state.get("model_trained", False):
            clear_button = st.button("Clear Results", type="secondary")
            if clear_button:
                st.session_state.model_trained = False
                st.session_state.cv_results = None
                st.session_state.fitted_models = None
                st.session_state.holdout_metrics = None
                st.session_state.ext_metrics_all = None
                st.session_state.ext_metrics_ad = None
                st.session_state.enable_internal_split = None
                st.rerun()

    # Require explicit Run click before any processing
    if not 'run_button' in locals() or not run_button:
        if not st.session_state.get("model_trained", False):
            st.info("Upload data and select options on the left, then click Run.")
        else:
            # Display saved results if model is already trained
            display_saved_results()
        return

    if train_file is None:
        st.info("Upload a training dataset to begin.")
        return

    # Read training data
    if train_file.name.lower().endswith(".csv"):
        df_train = pd.read_csv(train_file)
        # Try to find SMILES column heuristically
        smiles_col = None
        for col in df_train.columns:
            if col.strip().upper() in ("SMILES", "CANONICAL_SMILES", "Smi", "SMI"):
                smiles_col = col
                break
        if smiles_col is None:
            st.error("CSV must contain a SMILES column.")
            return
        if not target_name:
            st.error("Specify target column name in the sidebar and click Run again.")
            return
        y = get_series_column(df_train, target_name)
        smiles = get_series_column(df_train, smiles_col).astype(str).tolist()
    else:
        df_train = read_sdf(train_file.getvalue())
        smiles = get_series_column(df_train, "SMILES").astype(str).tolist()
        if not target_name or target_name not in df_train.columns:
            st.error("Provide existing property name from SDF as target column in the sidebar and click Run again.")
            return
        y = get_series_column(df_train, target_name)

    # Infer task
    if task_type == "Auto":
        is_classification = (y.nunique() <= 20 and set(y.dropna().unique()).issubset({0, 1}) or y.dtype.name in ("bool"))
    else:
        is_classification = (task_type == "Classification")

    st.write(f"Detected task: {'Classification' if is_classification else 'Regression'}")

    # Standardize molecules
    st.subheader("Structure standardization")
    prog = st.progress(0, text="Standardizing molecules...")
    mols = []
    for i, s in enumerate(smiles):
        mols.append(smiles_to_mol(s))
        if (i+1) % max(1, len(smiles)//100 or 1) == 0:
            prog.progress(min(100, int((i+1) / max(1, len(smiles)) * 100)), text=f"Standardizing molecules... {i+1}/{len(smiles)}")
    prog.progress(100, text="Standardization complete")
    valid_mask = [m is not None for m in mols]
    n_valid = sum(valid_mask)
    st.write(f"Valid molecules: {n_valid} / {len(mols)}")
    if n_valid == 0:
        st.error("No valid molecules after standardization.")
        return

    # Compute descriptors
    st.subheader("Descriptor calculation")
    prog2 = st.progress(0, text="Computing descriptors...")
    X_df = compute_selected_descriptors(mols, desc_opts)
    prog2.progress(100, text="Descriptors ready")
    if X_df.empty:
        st.error("No descriptors were computed. Select at least one descriptor family.")
        return
    st.write(f"Descriptor matrix shape: {X_df.shape}")

    # Align y with X_df
    X_df["_idx"] = np.arange(len(X_df))
    df_y = pd.DataFrame({"_idx": np.arange(len(y)), "y": y.values})
    data = X_df.merge(df_y, on="_idx", how="left").drop(columns=["_idx"]) 
    data = data.loc[valid_mask].reset_index(drop=True)
    y = data.pop("y").values
    
    # Fill NaN values with 0 before converting to numpy array
    data = data.fillna(0)
    X = data.values.astype(float)

    # Train/test split indices based on original rows retained
    kept_smiles = [s for s, ok in zip(smiles, valid_mask) if ok]
    
    if enable_internal_split and split_mode is not None and test_size is not None:
        tr_idx, te_idx = split_dataset(pd.DataFrame(index=np.arange(len(kept_smiles))), pd.Series(y), kept_smiles, split_mode, is_classification, test_size, int(st.session_state["RANDOM_STATE"]))
    else:
        # Use all data for training if internal split is disabled
        tr_idx = pd.Index(range(len(kept_smiles)))
        te_idx = pd.Index([])  # Empty since we don't use internal test

    # Proceeding only after Run was pressed (handled above)

    # Cross-validate models
    st.subheader("Model training with 5-fold CV and grid search")
    # Build models and search spaces from UI selections
    models = get_models_from_ui(is_classification, selected_models, fixed_params)
    if not models:
        st.error("Select at least one model in the sidebar.")
        return
    if enable_internal_split and split_mode is not None and test_size is not None:
        cv_results, fitted = cross_validate_models(X[tr_idx], y[tr_idx], is_classification, int(st.session_state["RANDOM_STATE"]), models, search_spaces, device, cpu_jobs, gpu_count)
    else:
        cv_results, fitted = cross_validate_models(X, y, is_classification, int(st.session_state["RANDOM_STATE"]), models, search_spaces, device, cpu_jobs, gpu_count)
    
    # Save results to session state
    st.session_state.model_trained = True
    st.session_state.cv_results = cv_results
    st.session_state.fitted_models = fitted
    st.session_state.is_classification = is_classification
    st.session_state.X_train = X
    st.session_state.y_train = y
    st.session_state.tr_idx = tr_idx
    st.session_state.te_idx = te_idx
    st.session_state.desc_opts = desc_opts
    st.session_state.enable_internal_split = enable_internal_split
    
    st.dataframe(cv_results.reset_index(drop=True))

    # Internal hold-out evaluation (only if enabled and no external test file)
    if enable_internal_split and test_file is None and len(te_idx) > 0:
        st.subheader("Internal hold-out evaluation")
        st.info("""
        **Internal hold-out evaluation** использует часть исходного датасета для тестирования. 
        Это помогает оценить, как модель работает на данных, которые были частью исходного распределения.
        """)
        holdout_metrics = []
        for name in top_models:
            model = fitted[name]
            model.fit(X[tr_idx], y[tr_idx])
            pred = model.predict(X[te_idx])
            if is_classification:
                acc = accuracy_score(y[te_idx], pred)
                ba = balanced_accuracy_score(y[te_idx], pred)
                mcc = matthews_corrcoef(y[te_idx], pred)
                holdout_metrics.append({"Model": name, "Test_ACC": acc, "Test_BA": ba, "Test_MCC": mcc})
            else:
                r2 = r2_score(y[te_idx], pred)
                rmse = math.sqrt(mean_squared_error(y[te_idx], pred))
                holdout_metrics.append({"Model": name, "Test_Q2": r2, "Test_RMSE": rmse})
        
        # Save holdout metrics to session state
        st.session_state.holdout_metrics = pd.DataFrame(holdout_metrics)
        st.dataframe(st.session_state.holdout_metrics)

    # Model selection for downstream prediction/export and option to save model
    chosen_model_name = None

    # Select top 3
    sort_col = "CV_ACC" if is_classification else "CV_Q2"
    top_models = cv_results.sort_values(by=sort_col, ascending=False).head(3)["Model"].tolist()
    st.write(f"Top models: {', '.join(top_models)}")
    chosen_model_name = st.selectbox("Model to use for prediction/export", options=top_models if top_models else list(models.keys()))
    # Save chosen model controls (always visible after training)
    if chosen_model_name in fitted:
        col1, col2 = st.columns([2, 1])
        with col1:
            default_fname = f"model_{chosen_model_name}.joblib"
            filename = st.text_input("Save selected model as", value=default_fname, key="save_model_name",
                                   help="Enter full path: /path/to/directory/model_name.joblib")
        with col2:
            save_clicked = st.button("Save model", key="save_model_btn")
        
        if save_clicked:
            try:
                import joblib
                import os
                # Create directory if it doesn't exist
                save_dir = os.path.dirname(filename) if os.path.dirname(filename) else "."
                os.makedirs(save_dir, exist_ok=True)
                
                # Save the model
                joblib.dump(fitted[chosen_model_name], filename)
                st.success(f"✅ Model saved to: {os.path.abspath(filename)}")
                
                # Show file info
                file_size = os.path.getsize(filename) / (1024 * 1024)  # MB
                st.info(f"File size: {file_size:.2f} MB")
                
            except Exception as e:
                st.error(f"❌ Failed to save model: {e}")
                st.error(f"Please check the file path and permissions.")


    # External test set
    if test_file is not None:
        st.subheader("External test set evaluation with Applicability Domain")
        # Load test
        if test_file.name.lower().endswith(".csv"):
            df_test = pd.read_csv(test_file)
            t_smiles_col = None
            for col in df_test.columns:
                if col.strip().upper() in ("SMILES", "CANONICAL_SMILES", "Smi", "SMI"):
                    t_smiles_col = col
                    break
            if t_smiles_col is None:
                st.error("Test CSV must contain a SMILES column.")
                return
            y_test = None
            if test_target_name and test_target_name in df_test.columns:
                y_test = get_series_column(df_test, test_target_name).values
            test_smiles = get_series_column(df_test, t_smiles_col).astype(str).tolist()
        else:
            df_test = read_sdf(test_file.getvalue())
            test_smiles = get_series_column(df_test, "SMILES").astype(str).tolist()
            y_test = None
            if test_target_name and test_target_name in df_test.columns:
                y_test = get_series_column(df_test, test_target_name).values

        prog3 = st.progress(0, text="Standardizing test molecules...")
        test_mols = []
        for i, s in enumerate(test_smiles):
            test_mols.append(smiles_to_mol(s))
            if (i+1) % max(1, len(test_smiles)//100 or 1) == 0:
                prog3.progress(min(100, int((i+1) / max(1, len(test_smiles)) * 100)), text=f"Standardizing test molecules... {i+1}/{len(test_smiles)}")
        prog3.progress(100, text="Test standardization complete")
        test_valid_mask = [m is not None for m in test_mols]
        test_mols = [m if ok else None for m, ok in zip(test_mols, test_valid_mask)]
        prog4 = st.progress(0, text="Computing test descriptors...")
        X_test_df = compute_selected_descriptors(test_mols, desc_opts)
        prog4.progress(100, text="Test descriptors ready")
        if X_test_df.empty:
            st.warning("No descriptors computed for test set.")
            return
        # Fill NaN values with 0 before converting to numpy array
        X_test_df = X_test_df.fillna(0)
        X_test = X_test_df.values.astype(float)

        # AD check using Dc = Z*sigma + y_bar on Euclidean NN distances (Z=0.5)
        if enable_internal_split and split_mode is not None and test_size is not None:
            ad_mask, Dc, y_bar, sigma = ad_dc_threshold(X[tr_idx], X_test, Z=0.5)
        else:
            ad_mask, Dc, y_bar, sigma = ad_dc_threshold(X, X_test, Z=0.5)
        st.write(f"Inside AD: {int(ad_mask.sum())}/{len(ad_mask)}")

        # Evaluate top models on all molecules and AD-filtered set
        ext_metrics_all = []
        ext_metrics_ad = []
        for name in top_models:
            model = fitted[name]
            # Use the already fitted model from cross-validation
            pred_all = model.predict(X_test)
            pred_ad = pred_all[ad_mask]
            
            if y_test is not None:
                y_all = np.array(y_test)
                y_ad = y_all[ad_mask]
                
                if is_classification:
                    # Metrics for all molecules
                    ext_metrics_all.append({
                        "Model": name,
                        "All_ACC": accuracy_score(y_all, pred_all),
                        "All_BA": balanced_accuracy_score(y_all, pred_all),
                        "All_MCC": matthews_corrcoef(y_all, pred_all),
                        "N_molecules": len(y_all)
                    })
                    # Metrics for AD molecules only
                    ext_metrics_ad.append({
                        "Model": name,
                        "AD_ACC": accuracy_score(y_ad, pred_ad),
                        "AD_BA": balanced_accuracy_score(y_ad, pred_ad),
                        "AD_MCC": matthews_corrcoef(y_ad, pred_ad),
                        "N_molecules": len(y_ad)
                    })
                else:
                    # Metrics for all molecules
                    ext_metrics_all.append({
                        "Model": name,
                        "All_Q2": r2_score(y_all, pred_all),
                        "All_RMSE": math.sqrt(mean_squared_error(y_all, pred_all)),
                        "N_molecules": len(y_all)
                    })
                    # Metrics for AD molecules only
                    ext_metrics_ad.append({
                        "Model": name,
                        "AD_Q2": r2_score(y_ad, pred_ad),
                        "AD_RMSE": math.sqrt(mean_squared_error(y_ad, pred_ad)),
                        "N_molecules": len(y_ad)
                    })
        
        if ext_metrics_all and ext_metrics_ad:
            st.session_state.ext_metrics_all = pd.DataFrame(ext_metrics_all)
            st.session_state.ext_metrics_ad = pd.DataFrame(ext_metrics_ad)
            
            # Display results for all molecules
            st.subheader("Метрики для всех молекул тестового набора")
            st.dataframe(st.session_state.ext_metrics_all)
            
            # Display results for AD molecules only
            st.subheader("Метрики для молекул в области применения (AD)")
            st.dataframe(st.session_state.ext_metrics_ad)

        # Export predictions for chosen model on test set
        if chosen_model_name in fitted:
            mdl = fitted[chosen_model_name]
            # Use the already fitted model from cross-validation
            yhat_all = mdl.predict(X_test)
            export_df = pd.DataFrame({
                "SMILES": test_smiles,
                "Prediction": yhat_all,
                "In_AD": ad_mask
            })
            if y_test is not None:
                export_df["Target"] = y_test
            st.download_button("Download test predictions (CSV)", data=export_df.to_csv(index=False).encode('utf-8'), file_name="test_predictions_with_AD.csv", mime="text/csv")

    # Independent prediction dataset section (only after training, depends on chosen model)
    st.subheader("Prediction Dataset")
    pred_file = st.file_uploader("Prediction set (CSV or SDF)", type=["csv", "sdf"], key="pred")
    if pred_file is not None and chosen_model_name in fitted:
        st.subheader("Independent prediction dataset")
        # Load prediction set
        if pred_file.name.lower().endswith(".csv"):
            df_pred = pd.read_csv(pred_file)
            p_smiles_col = None
            for col in df_pred.columns:
                if col.strip().upper() in ("SMILES", "CANONICAL_SMILES", "Smi", "SMI"):
                    p_smiles_col = col
                    break
            if p_smiles_col is None:
                st.error("Prediction CSV must contain a SMILES column.")
                df_pred = None
        else:
            df_pred = read_sdf(pred_file.getvalue())
            p_smiles_col = "SMILES"

        if df_pred is not None:
            pred_smiles = get_series_column(df_pred, p_smiles_col).astype(str).tolist()
            progp1 = st.progress(0, text="Standardizing prediction molecules...")
            pred_mols = []
            for i, s in enumerate(pred_smiles):
                pred_mols.append(smiles_to_mol(s))
                if (i+1) % max(1, len(pred_smiles)//100 or 1) == 0:
                    progp1.progress(min(100, int((i+1) / max(1, len(pred_smiles)) * 100)), text=f"Standardizing prediction molecules... {i+1}/{len(pred_smiles)}")
            progp1.progress(100, text="Prediction standardization complete")

            progp2 = st.progress(0, text="Computing prediction descriptors...")
            X_pred_df = compute_selected_descriptors(pred_mols, desc_opts)
            progp2.progress(100, text="Prediction descriptors ready")
            if not X_pred_df.empty:
                # Fill NaN values with 0 before converting to numpy array
                X_pred_df = X_pred_df.fillna(0)
                X_pred = X_pred_df.values.astype(float)
                if enable_internal_split and split_mode is not None and test_size is not None:
                    ad_mask_pred, Dc_pred, ybar_pred, sigma_pred = ad_dc_threshold(X[tr_idx], X_pred, Z=0.5)
                else:
                    ad_mask_pred, Dc_pred, ybar_pred, sigma_pred = ad_dc_threshold(X, X_pred, Z=0.5)
                model = fitted[chosen_model_name]
                # Model is already fitted from cross-validation
                yhat_all = model.predict(X_pred)
                out_df = pd.DataFrame({
                    "SMILES": pred_smiles,
                    "Prediction": yhat_all,
                    "In_AD": ad_mask_pred
                })
                st.write(f"Inside AD: {int(ad_mask_pred.sum())}/{len(ad_mask_pred)}")
                st.dataframe(out_df.head(50))
                st.download_button("Download predictions (CSV)", data=out_df.to_csv(index=False).encode('utf-8'), file_name="predictions_with_AD.csv", mime="text/csv")


if __name__ == "__main__":
    build_app()


