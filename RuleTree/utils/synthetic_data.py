import numpy as np
import pandas as pd
import warnings
from scipy.stats import gaussian_kde
from sklearn.utils import check_random_state
from typing import Optional, List, Tuple

from sdv.metadata import Metadata
from sdv.single_table import GaussianCopulaSynthesizer
from sdv.evaluation import evaluate_quality as sdv_evaluate_quality
from RuleTree.tree.TrepanNodeOptimized import Constraint


class SyntheticDataGenerator:
    """
    Generatore di dati sintetici per TREPAN.
    Modella le distribuzioni delle feature a partire da X_train ('kde' o 'sdv')
    e genera campioni rispettando vincoli (constraints) e regole m-of-n.
    """
    def __init__(
        self, 
        X_train: np.ndarray, 
        random_state=None, 
        categorical_features: Optional[List[int]] = None,
        generator_type: str = 'kde'
    ):
        self.X_train = np.asarray(X_train)
        self.rng = check_random_state(random_state)
        self.n_features = self.X_train.shape[1]
        self.categorical_features = categorical_features
        self.generator_type = generator_type
        self.pool_factor = 10 if generator_type == 'sdv' else 20

        # Pre-calcola le distribuzioni per ogni feature (usate da 'kde' o come fallback)
        self._precompute_distributions()

        # Se richiesto 'sdv', addestra il GaussianCopulaSynthesizer classico di SDV
        self.sdv_model = None
        if self.generator_type == 'sdv' and len(self.X_train) >= 5:
            try:
                df_real, metadata = self._build_sdv_df_and_metadata(self.X_train)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    self.sdv_model = GaussianCopulaSynthesizer(metadata, enforce_min_max_values=True)
                    self.sdv_model.fit({'table' : df_real})
            except Exception as e:
                print(f"[ERRORE FIT SDV]: {e}")
                self.sdv_model = None

    def _build_sdv_df_and_metadata(self, X: np.ndarray):
        """Crea DataFrame e Metadata SDV evitando std=0 sulle colonne 'numerical'."""
        col_names = [f"feat_{i}" for i in range(self.n_features)]
        df = pd.DataFrame(X, columns=col_names)
        cat_set = set(self.categorical_features) if self.categorical_features is not None else set()

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            metadata = Metadata._detect_from_dataframe(data=df, table_name='table')
            try:
                metadata.remove_primary_key(table_name='table')
            except Exception:
                pass

            for i in range(self.n_features):
                col_name = f"feat_{i}"
                if (i in cat_set) or (df[col_name].nunique(dropna=True) <= 1) or (df[col_name].std() < 1e-12):
                    target_sdtype = 'categorical'
                else:
                    target_sdtype = 'numerical'
                metadata.update_column(column_name=col_name, sdtype=target_sdtype)

        return df, metadata

    def _precompute_distributions(self):
        """Per ogni feature, salva valori unici, KDE, e se è categorica."""
        self.feature_info = []
        for f in range(self.n_features):
            col = self.X_train[:, f].astype(float)
            uniq, counts = np.unique(col, return_counts=True)

            is_cat = (self.categorical_features is not None and f in self.categorical_features)
            
            kde = None
            if not is_cat and len(uniq) > 1:
                try:
                    kde = gaussian_kde(col)
                except np.linalg.LinAlgError:
                    kde = None
            
            self.feature_info.append({
                'is_cat': is_cat,
                'uniq': uniq,
                'counts': counts,
                'kde': kde,
                'min_val': float(np.min(col)),
                'max_val': float(np.max(col))
            })

    def _draw_feature_column(self, f_idx: int, n_samples: int, 
                             min_bound: Optional[float] = None,
                             max_bound: Optional[float] = None) -> np.ndarray:
        info = self.feature_info[f_idx]
        min_bound = max(min_bound, info['min_val']) if min_bound is not None else info['min_val']
        max_bound = min(max_bound, info['max_val']) if max_bound is not None else info['max_val']
        
        if min_bound > max_bound:
            return np.full(n_samples, (min_bound + max_bound) / 2.0)

        if info['is_cat']:
            valid_mask = (info['uniq'] >= min_bound) & (info['uniq'] <= max_bound)
            valid_vals = info['uniq'][valid_mask]
            valid_counts = info['counts'][valid_mask]
            
            if len(valid_vals) == 0:
                idx_closest = np.argmin(np.abs(info['uniq'] - (min_bound + max_bound)/2))
                return np.full(n_samples, info['uniq'][idx_closest])
            
            probs = valid_counts / valid_counts.sum()
            return self.rng.choice(valid_vals, size=n_samples, p=probs)
        else:
            if info['kde'] is not None:
                try:
                    samples = info['kde'].resample(n_samples, seed=self.rng)[0]
                    return np.clip(samples, min_bound, max_bound)
                except Exception:
                    pass
            return self.rng.uniform(min_bound, max_bound, size=n_samples)

    def _apply_constraints(self, samples: np.ndarray, constraints: List[Constraint]) -> np.ndarray:
        if not constraints:
            return samples
        mask = np.ones(samples.shape[0], dtype=bool)
        for c in constraints:
            col = samples[:, c.feature_index]
            if c.operator == "<=": mask &= (col <= c.value)
            elif c.operator == ">=": mask &= (col >= c.value)
            elif c.operator == "==": mask &= (col == c.value)
            elif c.operator == "!=": mask &= (col != c.value)
            elif c.operator == ">": mask &= (col > c.value)
            elif c.operator == "<": mask &= (col < c.value)
        return samples[mask]

    def _apply_m_of_n_rules(self, samples: np.ndarray, 
                            m_of_n_rules: List[Tuple[int, List, bool]]) -> np.ndarray:
        if not m_of_n_rules:
            return samples
        mask = np.ones(samples.shape[0], dtype=bool)
        for m, conditions, is_left in m_of_n_rules:
            satisfied_counts = np.zeros(samples.shape[0], dtype=int)
            for feat_idx, thresh, op in conditions:
                col = samples[:, feat_idx]
                if op == "<=": satisfied_counts += (col <= thresh).astype(int)
                elif op == "==": satisfied_counts += (col == thresh).astype(int)
                elif op == "!=": satisfied_counts += (col != thresh).astype(int)
                elif op == ">": satisfied_counts += (col > thresh).astype(int)
            
            rule_ok = (satisfied_counts >= m)
            if not is_left:
                rule_ok = ~rule_ok
            mask &= rule_ok
        return samples[mask]

    def generate(
        self,
        n_samples: int,
        constraints: Optional[List[Constraint]] = None,
        m_of_n_rules: Optional[List[Tuple[int, List, bool]]] = None,
        return_all: bool = False,
    ) -> np.ndarray:
        constraints = constraints or []
        m_of_n_rules = m_of_n_rules or []
        pool_size = n_samples * self.pool_factor
        samples = None

        # 1. Generazione classica SDV 
        if self.generator_type == 'sdv' and self.sdv_model is not None:
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    df_sampled = self.sdv_model.sample(num_rows=pool_size)

                if isinstance(df_sampled, dict):
                    df_sampled = list(df_sampled.values())[0]
                

                samples = df_sampled.to_numpy(dtype=float)
            except Exception as e:
                print(f"[GEN-SDV] SAMPLE FALLITO: {e}")
                samples = None

        # 2. Generazione KDE (se selezionato 'kde' o come fallback)
        if samples is None:
            mins = np.array([info["min_val"] for info in self.feature_info])
            maxs = np.array([info["max_val"] for info in self.feature_info])
            for c in constraints:
                f_idx = c.feature_index
                val = float(c.value)
                if c.operator in ("<=", "<"): maxs[f_idx] = min(maxs[f_idx], val)
                elif c.operator in (">=", ">"): mins[f_idx] = max(mins[f_idx], val)
                elif c.operator == "==":
                    mins[f_idx] = max(mins[f_idx], val)
                    maxs[f_idx] = min(maxs[f_idx], val)

            samples = np.zeros((pool_size, self.n_features))
            for f in range(self.n_features):
                samples[:, f] = self._draw_feature_column(f, pool_size, mins[f], maxs[f])
        
        # 3. Filtri del ramo corrente
        samples = self._apply_constraints(samples, constraints)
        samples = self._apply_m_of_n_rules(samples, m_of_n_rules)
        
        if return_all:
            return samples
        return samples[:n_samples] if len(samples) >= n_samples else samples


    def evaluate_quality(self, X_synth: np.ndarray, verbose: bool = False):
        """
        Chiama la funzione evaluate_quality di SDV sui dati appena generati nel nodo,
        convertendo a 'categorical' le colonne localmente costanti (std=0) per evitare 0/0 = NaN.
        """
        if len(self.X_train) < 5 or len(X_synth) < 5:
            return None
        try:
            col_names = [f"feat_{i}" for i in range(self.n_features)]
            df_real, metadata = self._build_sdv_df_and_metadata(self.X_train)
            df_synth = pd.DataFrame(X_synth, columns=col_names)


            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                report = sdv_evaluate_quality(
                    real_data={'table': df_real},
                    synthetic_data={'table': df_synth},
                    metadata=metadata,
                    verbose=verbose
                )

            # Fallback se SDMetrics scarta tutte le coppie per bassa correlazione reale:
            # calcola la CorrelationSimilarity classica di SDV su tutte le coppie con varianza > 0
            pair_scores = []
            for i in range(self.n_features):
                for j in range(i + 1, self.n_features):
                    r_i = df_real.iloc[:, i].to_numpy(dtype=float)
                    r_j = df_real.iloc[:, j].to_numpy(dtype=float)
                    s_i = df_synth.iloc[:, i].to_numpy(dtype=float)
                    s_j = df_synth.iloc[:, j].to_numpy(dtype=float)
                    if np.std(r_i) > 1e-12 and np.std(r_j) > 1e-12 and np.std(s_i) > 1e-12 and np.std(s_j) > 1e-12:
                        c_r = np.corrcoef(r_i, r_j)[0, 1]   # ρ tra colonna i e colonna j, dati REALI
                        c_s = np.corrcoef(s_i, s_j)[0, 1]   # ρ tra colonna i e colonna j, dati SINTETICI
                        if not np.isnan(c_r) and not np.isnan(c_s):
                            pair_scores.append(1.0 - abs(c_r - c_s) / 2.0)
            report._fallback_trends = float(np.mean(pair_scores)) if pair_scores else np.nan
            return report
        except Exception as e:
            print(f"[ERRORE EVALUATE_QUALITY SDV]: {e}")
            return None
    
    def estimate_reach(self, constraints, m_of_n_rules, n_samples=1000):
        pool_size = n_samples * self.pool_factor
        samples = self.generate(n_samples, constraints, m_of_n_rules, return_all=True)
        reach = len(samples) / float(pool_size)
        return min(1.0, max(0.0, reach))
    
    def sample_constrained(self, n_samples, constraints, m_of_n_rules):
        return self.generate(n_samples, constraints, m_of_n_rules, return_all=False)