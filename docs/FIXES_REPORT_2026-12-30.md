# Rapport de corrections — 2026-12-30

Branche : `arena/eac1d1d8-xeno-arch` (base `ca26fb0`).
Objectif : corriger les 4 défauts majeurs identifiés lors du review et du rapport de test,
puis tester, vérifier, et livrer.

## 1. Corrections apportées

### 1.1 `xeno_arch/xeno_format.py` — gradients exacts du trainer micro-LM (**bug majeur**)

**Problème :** `_train_micro_xeno_np` n'effectuait **aucune mise à jour des poids
Q/K/V de l'attention** (et le backward de RMSNorm était tronqué à sa partie diagonale).
Le modèle « apprenait » uniquement via `lm_head`, `tok_emb` et les poids FFN.

**Correction :** refonte complète du backward en mode reverse exact :
- nouveaux helpers : `_rmsnorm_bwd` (incluant le terme de correction de moyenne),
  `_rope_apply` / `_rope_apply_inv`, `_init_micro_lm_params`, `_micro_lm_rope_tables`,
  `_micro_lm_forward_loss`, `_micro_lm_backward` ;
- `_train_micro_xeno_np` rewritten pour utiliser ces helpers ; tous les poids
  (Q, K, V, O, RMSNorm attn/ffn/finale, SwiGLU, tok_emb, lm_head) sont maintenant
  mis à jour avec des gradients analytiques exacts ;
- correction de deux erreurs détectées par vérification numérique :
  - `d_attn` : dérivée manquante de la projection O (`d_attn = d_x_mid @ ow`) ;
  - transposition des gradients de Q/K/V (`d.T @ h1` au lieu de `h1.T @ d`).

**Vérification :** comparaison analytique contre gradients finis (eps = 2e-3) sur
toutes les matrices de poids — **erreur max ≤ 4.3e-4** (bruit float32, tout à fait
normal). Apprentissage réel : loss **5.6653 → 1.5587** sur 120 étapes.

### 1.2 `xeno_arch/verify_cert.py` — vérification indépendante des receipts (**faille de confiance**)

**Problème :** `verify_proof_receipt` acceptait les hashes `lean4_certs` auto-attestés
dans le receipt, sans les recouper avec les fichiers sur disque. Un receipt falsifié
avec un hash `lean4_certs` arbitraire passait la vérification (`ok=True`).

**Correction :**
- hachage indépendant des certificats Lean 4 depuis `results/lean4/*.lean`
  (`lean4_hashes_match`, en mode fail-closed) ;
- avec `replay=True`, les invariants du « exact bucket » sont redérivés d'une
  exécution live et comparés aux assertions du receipt
  (`replay_exact_bucket_match`), au lieu d'être seulement lus.

**Vérification :** un receipt avec hash `lean4_certs` falsifié est désormais rejeté
(`ok=False`) ; un receipt authentique généré par la CLI passe les **11 checks**
(dont les 2 nouveaux).

### 1.3 `xib_v4/__init__.py` — `__all__` pointant sur des attributs inexistants

**Problème :** `__all__` exportait `run_b9` / `run_b10` / `run_b9_b10` qui n'étaient
jamais importés dans `__init__.py` → `from xib_v4 import *` levait `AttributeError`.

**Correction :** import explicite `from .b9_b10_stack import run_b9, run_b10, run_b9_b10`.

**Vérification :** `from xib_v4 import *` expose désormais `['run_b9', 'run_b10', 'run_b9_b10']`.

### 1.4 `xib_v3/quant_spec.py` — offset corpus hardcodé hors limites (**bug réel**)

**Problème :** `combined_corpus[5000 - q_len:5000]` pointait en dehors du corpus
(3516 tokens au plus) → slice vide → `np.stack` levait `ValueError` → `run_xib_v3`
échouait intégralement.

**Correction :** `far_end = min(5000, len(combined_corpus))` — le vecteur de test
« hit lointain » est maintenant tronqué à la longueur du corpus.

**Vérification :** `python -m xib_v3.run_xib_v3` **passe** (5.16 s) ; la section
`quant_spec.suffix_spec` produit des résultats complets (hit rates, acceptance, speedups).

## 2. Tests et vérifications

| Suite | Résultat |
|---|---|
| `pytest tests/ -q` | **68 tests : 67 passés, 1 skipped** (skip = `torch` absent, pas un code) |
| `xib_v1.run_benchmark` | **PASS** — XENO-SYNTH 99.56 (leaderboard, meilleur score) |
| `xib_v1.run_vtrain_bench` | **PASS** — 6 certificats, speedups 381.5x / 72.0x / 1.69x, TinyLM loss 4.75 → 0.014 |
| `xib_v3.run_xib_v3` | **PASS** (échouait avant la fix 1.4) |
| `xib_v4` B1–B8 | **PASS** (B9 dépend de `clang --target=wasm32`, absent dans l'environnement — non lié au code) |
| `tools/bench_ci.py` | **PASS** (WASM 12/12, CRC32C / Freivalds stables) |
| `tools/bench_vs_external.py` | **PASS** (déterminisme, f61, finite_ratio) |
| Receipts e2e (CLI + API) | **PASS** — génération, `--check-cert --replay`, 11 checks |
| Gradients finis vs analytiques | **PASS** — erreur max 4.3e-4 sur tous les poids |

Notes environnementales (non liées au code, déjà documentées) :
- `clang` absent → shim `/tmp/bin/clang → gcc` (fonctionne en AVX-512, pas en wasm32) ;
- `torch` absent → un test skippé ;
- `xib_v2`/B9 restent bloqués par le compilateur wasm32 manquant, pas par les corrections.

## 3. Fichiers modifiés

- `xeno_arch/xeno_format.py` — backward exact du micro-LM + gestion d'erreur de `run_cpu_inference`
- `xeno_arch/verify_cert.py` — vérification indépendante des receipts
- `xib_v4/__init__.py` — imports pour `__all__`
- `xib_v3/quant_spec.py` — clamp de l'offset corpus
- `docs/FIXES_REPORT_2026-12-30.md` — ce rapport
