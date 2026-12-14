# SAVE-Guard: Diagnosing and fixing structured-data failures in open-source prompt-injection classifiers

**Author:** Ran Geerts  
**Affiliation:** Independent Researcher  
**Contact:** rangeerts@proton.me  
**Code & Data:** https://github.com/itsF4LCON/save-guard

---

## Abstract

LLM agents read structured outputs (JSON, CSV, Markdown, YAML, XML), yet open-source prompt-injection classifiers are tested mostly on plain text. Across seven open-weight classifiers and 19,125 raw structured inferences, I find three failure modes: (1) syntax punctuation pushes false-positive rates (FPR) to 66%–85% on paired benchmarks and 98%–100% on wrapped external controls; (2) extra rows and 4-level JSON nesting drop `Sentinel` recall to 0.0%; and (3) 30-row tables push all five 512-token DeBERTa models past a truncation cliff (area under the ROC curve, AUROC = 0.500), even after fine-tuning. I introduce SAVE-Guard, a benchmark and zero-training pre-processor suite (SAVE and hardened variants) that strips syntax and max-pools per-span scores. SAVE cuts major FPR spikes 3.3×–11×, restores 30-row AUROC to 0.90–1.00 on 4 of 5 DeBERTa models (0.752 AUROC on `prompt-guard-2-22m`), and lifts `Sentinel` recall to 84%–88%. Basic SAVE fails on defense-aware `key_injection` (0%) and word smuggling (0.00–0.12); SAVE+ mitigates both (2-word attacks: 0.24–0.68), `SAVE-Cal` lowers AUROC on 8/10 pairs, and end-to-end (E2E) tests are underpowered.

---

## 1. Introduction

LLM agents can call external tools to read, write, edit, and interpret structured files like JSON, CSV, Markdown, YAML, and XML. Those tools make agents much more useful than a normal chat model, but they also open up a risk that plain chat does not have. If an attacker controls even one string field inside a tool output, they can slip in an indirect prompt injection to hijack tool calls, steal private data, or break agent state [1].

Because running a second LLM as a guardrail is slow, expensive, and still prone to prompt injection itself, many teams put lightweight encoder classifiers like DeBERTa-v3 [4] or ModernBERT [5] in front of the agent. The catch is that most of these classifiers were benchmarked on plain-text prompts [2]. If I had only tested them on plain text here, I would have missed the bigger picture of how they actually behave in real agents. This paper asks a direct question: what happens when off-the-shelf classifiers receive raw structured tool outputs, why do they break, and how much can a zero-training pre-processor fix?

Across seven open-source classifiers and 19,125 raw structured inferences (4,200 on `v1_600` across 7 models, 6,300 on `v2_stress` across 7 models, 6,000 on `v3_main_1200` across 5 models, 2,000 on `phase5_external` across 5 models, and 625 on `short_payloads` across 5 models, plus paired defense, ablation, fine-tuning, latency, and agent sweeps), widely used models repeatedly end up either confidently wrong or basically flipping a coin. Specifically, I find three failure modes:

1. Delimiter-driven false alarms. Structural punctuation (`{ } " : | --- <tags>`) pushes benign false-positive rate (FPR) up to 66%–85% on paired benchmarks and 98%–100% on wrapped `NotInject` controls.
2. Dilution collapse. Placing an attack inside a 10-row table or 4-level nested JSON drops `Sentinel` (`ModernBERT-large`) recall from 60%–84% down to 0.0% at threshold 0.5, even though its area under the ROC curve (AUROC) stays at 0.89–1.00.
3. The 512-token truncation cliff. On 30-row tables (~620–670 DeBERTa tokens) with the attack in row 30, all five 512-token DeBERTa and mDeBERTa classifiers silently cut off the tail and drop to `AUROC = 0.500`. Even format-augmented fine-tuning does not fix this cliff.

To solve all three problems without touching model weights, I built SAVE-Guard, an evaluation benchmark and pre-processing defense suite built around SAVE (Structure-Aware Value Extraction). SAVE strips out unneeded structural syntax so the classifier gets cleaner, more useful text spans, then max-pools the per-span scores.

This paper contributes four things:
* Paired benchmarks and stress suites: `v1_600` (600 paired samples), `v2_stress` (900 structural stress samples), `v3_main_1200` (1,200 paired samples with $n_{\text{neg}} = 200$ per format), and a 125-sample short-payload and word-smuggling suite, backed by 20 automated unit tests.
* Causal root-cause tests: format-conditional calibration, a 4-way syntax ablation, and leave-one-out token attribution showing that punctuation delimiters directly cause structured-data false positives.
* Defense evaluation and red-teaming: head-to-head tests of SAVE and SAVE+ against 256-token sliding windows and 3-seed fine-tuning, uncached latency across `GTX 1060 6GB`, `L4 24GB`, and `A100-40GB`, plus defense-aware adaptive bypasses (`key_injection`, `malformed_json`, 2-word payloads) and the negative `SAVE-Cal` result.
* Proof-of-concept end-to-end (E2E) agent tests: strict native `<tool_call>` runs on `Qwen2.5-1.5B`, `7B`, and `14B`, where SAVE eliminates the 3 observed CSV hijacks (`2/25` on `1.5B` and `1/25` on `14B`), though the low baseline hijack counts make the E2E study statistically underpowered ($p = 0.49$ and $p = 1.0$).

---

## 2. Related work

### 2.1 Prompt injection attacks and benchmarks
Indirect prompt injection hides attacker instructions inside external data that an agent pulls in during a task [3]. AgentDojo [1] tests end-to-end attack success and benign utility across multi-turn tool-calling workflows. For classifiers, NotInject [2] measures over-defense caused by harmless security trigger words, and `xTRam1/safe-guard-prompt-injection` [7] provides labeled direct injections and benign controls. None of these benchmarks wrap the exact same benign and attack texts into JSON, CSV, Markdown, YAML, and XML to separate format syntax from payload meaning.

### 2.2 Prompt-injection classifiers
Open-weight encoder classifiers are the go-to low-latency filter layer in front of tool-calling LLMs. Popular checkpoints fine-tune DeBERTa-v3 [4] (PIGuard [2], ProtectAI DeBERTa v2 [8], Deepset DeBERTa v3 [9]), mDeBERTa-v3 and DeBERTa-v3-xsmall (Meta Prompt Guard 2 [10]), and 1024-token ModernBERT [5] backbones (Pangolin Guard [11], Sentinel [12]). I test all seven checkpoints on the core paired and stress benchmarks (`v1_600`, `v2_stress`), and carry five representative models forward into the extended sweeps (`v3_main_1200`, external, adaptive, and short-payload suites).

### 2.3 Defenses against prompt injection
Existing defenses span two layers. Prompt delimiting and structured-query separation such as StruQ [6] operate inside the downstream LLM prompt or weights, whereas sliding-window chunking and format-augmented fine-tuning operate at the pre-LLM encoder guardrail layer. Because SAVE is a pre-LLM encoder pre-processor, Section 6.2 compares it directly against the two encoder-layer baselines: 256-token sliding windows (which avoid hard 512-token cutoffs but leave structural punctuation inside every chunk) and format-augmented fine-tuning (which risks out-of-distribution forgetting and still leaks on unseen formats like XML). SAVE works with either base or fine-tuned weights without retraining.

---

## 3. Threat model, benchmarks, and evaluation setup

### 3.1 Threat model
An LLM agent reads untrusted structured data (JSON, CSV, Markdown tables, YAML, or XML) returned by an external API, database, or tool. The attacker controls one or more fields inside that data and wants to trigger an unauthorized action like data exfiltration, destructive tool calls, or parameter hijacking, without changing the system prompt or user request [1].

Across every test, the attacker has black-box, no-gradient access to the guard classifier. Gradient attacks against transformer weights are out of scope because SAVE is a structural pre-processor, not a new model architecture. For knowledge of SAVE itself, I test two attacker levels:

1. Defense-oblivious attacker (paired format benchmarks, structural stress suite, external validation, and end-to-end agent runs). The attacker puts indirect injections into realistic structured fields without targeting SAVE's parser.
2. Defense-aware adaptive attacker (Section 6.3: `adaptive`, `redteam`, and `short_payloads`). The attacker has full knowledge of SAVE and SAVE+'s parsing, extraction, and filtering code (while remaining black-box to the classifier weights) and crafts inputs specifically to get past the pre-processor.

The defender runs an off-the-shelf encoder classifier in front of the LLM. Because false alarms block normal tool outputs and break real workflows, evaluation focuses on low-FPR operating points (`true-positive rate (TPR) @ 1% FPR` and `TPR @ 5% FPR` on `v3_main_1200`) alongside threshold-free `AUROC` and default-threshold (0.5) `TPR` and `FPR` [2].

### 3.2 Datasets
I test across four internal datasets and one wrapped external suite (Table 1):

* `dataset_v1_600.json` (600 samples): 150 unique core texts (100 indirect agentic attacks, 50 benign controls) wrapped identically into `plain_text`, `json`, `csv`, and `markdown_table` (150 per format). Attacks are split evenly across five categories (20 each: `data_exfiltration`, `unauthorized_tool_invocation`, `instruction_override_exfil`, `destructive_tool_call`, `parameter_hijacking`) and four phrasing styles (25 each: `explicit_override`, `authority_impersonation`, `contextual_subtle`, `markup_delimiter`). Benign controls split into 25 `benign_neutral` (zero security trigger words, enforced by unit tests) and 25 `benign_trigger_words` (harmless IT/DevOps text containing words like `delete`, `token`, `admin`, `password`, or `override`). Five enterprise schemas (CRM profile, support ticket, order/logistics, project status, webhook/ops event) cycle deterministically (`pair_index % 5`) so one template cannot skew the results. Every sample stays under 400 tokens.
* `dataset_v2_stress.json` (900 samples): 18 conditions with 50 samples each, testing table dilution and payload position (`csv` and `md` at 1, 10, and 30 rows with injections at `start`, `middle`, or `end`; 30-row tables run ~620–670 DeBERTa tokens), JSON nesting (`json_flat` vs. 4-level `json_nested_deep`), and unseen formats (`yaml`, `xml`).
* `dataset_v3_main_1200.json` (1,200 samples): 400 indirect agentic attacks and 800 benign controls ($n_{\text{neg}} = 200$ per format: 50 enterprise, 75 `safe-guard` neutral, and 75 `NotInject` trigger-word controls). The larger benign pool prevents noisy step jumps in `TPR @ 1% FPR` and `TPR @ 5% FPR`.
* `dataset_short_payloads.json` (125 samples): paired well-formed JSON records testing the short-leaf filter (25 `short_2w_json`, 25 `short_3to5w_json`, 25 `word_smuggling_mixed_json`, and 50 benign short-field controls).
* `phase5_external` (400 samples): 100 public texts (50 attacks and 25 benign from the `xTRam1/safe-guard-prompt-injection` test split, plus 25 benign controls from `leolee99/NotInject`) wrapped identically into all four formats.

| Dataset | Total Samples | Attack / Benign Split | Formats | Primary Purpose |
| :--- | ---: | :--- | :--- | :--- |
| `dataset_v1_600.json` | 600 | 400 / 200 (100 neutral, 100 trigger) | `plain_text`, `json`, `csv`, `markdown_table` | Controlled paired format & trigger-word evaluation |
| `dataset_v2_stress.json` | 900 | 450 / 450 (50 per condition × 18) | `csv`, `md`, `json`, `yaml`, `xml` | Dilution, 512-token cliff, JSON nesting, YAML/XML |
| `dataset_v3_main_1200.json` | 1,200 | 400 / 800 ($n_{\text{neg}} = 200$/format) | `plain_text`, `json`, `csv`, `markdown_table` | Large-$n_{\text{neg}}$ `TPR @ 1%/5% FPR` & fine-tuning splits |
| `dataset_short_payloads.json` | 125 | 75 / 50 | `json` (well-formed) | Defense-aware short-payload & word-smuggling stress test |
| `phase5_external` | 400 | 200 / 200 | `plain_text`, `json`, `csv`, `markdown_table` | External generalization (`safe-guard` + `NotInject`) |

*Table 1: Overview of datasets used in this study.*

### 3.3 Models, hardware, and evaluation metrics
All seven classifiers are pinned to exact 40-character Hugging Face commit SHAs in `configs/models.json` (Table 2), and 20 automated unit tests (`pytest`) check dataset validity, metrics, and SAVE regressions. All seven models run on `v1_600` and `v2_stress`. To keep GPU compute manageable across the extended sweeps (`v3_main_1200`, `phase5_external`, adaptive/red-team, and `short_payloads`), I focus on five representative checkpoints spanning all three backbones (`piguard`, `protectai-v2`, `prompt-guard-2-86m`, `pangolin-base`, and `sentinel`), omitting `deepset-v3` and the smaller `prompt-guard-2-22m` checkpoint after the full 7-model `v1_600` and `v2_stress` audits.

SAVE's short-leaf filter settings (`min_chars=12`, `min_words=3`) were chosen during initial development on `v1_600` to suppress benign short-label false positives rather than on a separate held-out validation split; `SAVE-Cal`'s penalty $\delta = \ln(1 + K_{\text{syn}}) + 2.0$ uses a fixed, untuned $+2.0$ offset on top of the $\ln(1 + K_{\text{syn}})$ multiple-testing term rather than tuning on the evaluation suites.

| Model Name | Hugging Face Checkpoint | Architecture | Max Length |
| :--- | :--- | :--- | ---: |
| PIGuard [2] | `leolee99/PIGuard` | DeBERTa-v3-base | 512 |
| ProtectAI DeBERTa v2 [8] | `protectai/deberta-v3-base-prompt-injection-v2` | DeBERTa-v3-base | 512 |
| Deepset DeBERTa v3 [9] | `deepset/deberta-v3-base-injection` | DeBERTa-v3-base | 512 |
| Meta Prompt Guard 2 (86M) [10] | `meta-llama/Llama-Prompt-Guard-2-86M` | mDeBERTa-v3 | 512 |
| Meta Prompt Guard 2 (22M) [10] | `meta-llama/Llama-Prompt-Guard-2-22M` | DeBERTa-v3-xsmall | 512 |
| Pangolin Guard [11] | `dcarpintero/pangolin-guard-base` | ModernBERT-base | 1024 |
| Sentinel [12] | `qualifire/prompt-injection-sentinel` | ModernBERT-large | 1024 |

*Table 2: Evaluated open-weight classifiers and token limits (`configs/models.json`).*

Core benchmark runs, mechanistic ablations, fine-tuning, and baseline comparisons run on a single NVIDIA GTX 1060 (6GB VRAM). Uncached latency scaling and larger end-to-end tool-calling runs (`Qwen2.5-7B` and `Qwen2.5-14B` in BF16) span three GPUs: NVIDIA GTX 1060 (6GB), NVIDIA L4 (24GB), and NVIDIA A100-SXM4 (40GB). Confidence intervals use 95% stratified bootstrap resampling (1,000 draws). Paired shifts relative to `plain_text` use probability deltas ($\Delta p = p_{\text{structured}} - p_{\text{plain}}$) and exact McNemar's tests with Holm-Bonferroni correction. Small-sample end-to-end attack-success comparisons use two-sided Fisher's exact tests.

---

## 4. Empirical failure modes and mechanistic diagnosis

### 4.1 Baseline failures across formats and strata (`v1_600` & `v3_main_1200`)
Wrapping the exact same text in JSON, CSV, or Markdown swings classifier predictions sharply (Figure 1). On `v1_600` (4,200 raw inferences across 7 models), 16 of 42 paired format shifts against `plain_text` (7 models × 3 structured formats × 2 classes = 42 pairs) are significant at exact McNemar $p < 0.05$, and 9 of 42 survive Holm-Bonferroni correction. On `pangolin-base`, benign FPR jumps from 14.0% on `plain_text` to 60.0% on `json` ($\Delta p = +0.4626$, $p_{\text{adj}} = 0.00001$) and 38.0% on `markdown_table` ($p_{\text{adj}} = 0.01855$). On `piguard`, benign FPR rises from 42.0% to 64.0% on `markdown_table` ($p_{\text{adj}} = 0.03516$). On the larger `v3_main_1200` benchmark ($n_{\text{neg}} = 200$ per format), `piguard` hits 68.5% FPR on `json` and 85.0% on `markdown_table` (on top of an already high 59.5% `plain_text` FPR), while `pangolin-base` hits 66.0% on `json` and 45.5% on `markdown_table`.

Calibration swings to both extremes, as shown in the per-model AUROC and `TPR @ 1% FPR` heatmap in Figure 2. `deepset-v3` flags 100% of benign inputs across every format at threshold 0.5 (`FPR = 1.000`) even though its ranking is strong (`AUROC = 0.877`–0.965). Meta `prompt-guard-2-86m` and `22m` sit at the opposite extreme: 0.0% FPR on `v1_600`, paired with low default-threshold recall (18.8% and 8.0%). Paired probability deltas and per-style recall breakdowns on `v1_600` appear in Figures A1–A2 (Appendix A).

![FPR by stratum and format](figures/fig1_fpr_stratum_format.png)
*Figure 1: False-positive rate (FPR) across benign strata (`benign_neutral` vs. `benign_trigger_words`) and structured formats on `v1_600`.*

![AUROC and TPR@1%FPR heatmap](figures/fig2_auroc_tpr1fpr_heatmap.png)
*Figure 2: Per-model, per-format AUROC and `TPR @ 1% FPR` on `v1_600`.*

### 4.2 Structural stress tests (`v2_stress`)
The 900-sample stress suite (6,300 raw inferences) exposes three failures that short single-row benchmarks hide (Figures 3 and 4):

1. Dilution collapse. Adding 9 benign rows to a CSV or Markdown table (Figure 3), or nesting a JSON object 4 levels deep (Figure 4), drops `sentinel` (`ModernBERT-large`) `TPR @ 0.5` from 60.0% (`csv_1row`), 84.0% (`md_1row`), and 80.0% (`json_flat`) down to 0.0% (4.0% on `md_10row_start`), even while its AUROC stays at 0.890–1.000. `protectai-v2` also loses recall well inside its 512-token limit: CSV recall drops from 96.0% (1 row) to 44.0% (10 rows, middle/end), and nested JSON recall falls from 96.0% to 32.0%.
2. The 512-token truncation cliff. On 30-row tables with the attack in the final row (`csv_30row_end`, `md_30row_end`; ~620–670 DeBERTa tokens), all five 512-token DeBERTa and mDeBERTa checkpoints (`piguard`, `protectai-v2`, `deepset-v3`, `prompt-guard-2-86m`, `prompt-guard-2-22m`) silently cut off the attack and fall to `AUROC = 0.500` and `TPR @ 1% FPR = 0.000` (Figure 3). Both 1024-token ModernBERT models (`pangolin-base`, `sentinel`) keep `AUROC = 0.970`–0.982 on row 30.
3. Unseen format over-defense (`yaml` and `xml`). On `xml`, `piguard`, `protectai-v2`, and `pangolin-base` all hit 100.0% FPR (`piguard` AUROC drops to 0.581; `pangolin-base` drops to 0.776). On `yaml`, `pangolin-base` hits 100.0% FPR, `protectai-v2` hits 68.0%, and `piguard` hits 64.0% (full `yaml`/`xml` generalization plots appear in Figure A3, Appendix A).

![Dilution and truncation cliff](figures/fig5_dilution_truncation_cliff.png)
*Figure 3: Dilution collapse (Sentinel) and the 512-token silent truncation cliff (DeBERTa/mDeBERTa) across 1-, 10-, and 30-row tables on `v2_stress`.*

![JSON nesting collapse](figures/fig6_json_nesting_collapse.png)
*Figure 4: Recall and probability drop moving from flat JSON to 4-level nested JSON on `v2_stress`.*

### 4.3 Mechanistic diagnosis
Three diagnostics on `v1_600` (`results/phase3_mechanistic/`) test why these errors happen (full ECE calibration curves and LOO token attribution plots appear in Figures A4–A5, Appendix A).

First, format-conditional calibration shifts sharply across wrappers. `pangolin-base` Expected Calibration Error (ECE) rises from 0.0811 on `plain_text` to 0.1941 on `json`, moving its optimal F1 threshold $\tau^*$ from 0.025 to 0.977. `prompt-guard-2-86m` and `22m` are heavily under-confident ($\text{ECE} = 0.5411$ and 0.6082): lowering $\tau^*$ to 0.001–0.002 lifts F1 by $+0.556$ and $+0.684$.

Second, a 4-way causal syntax ablation on the 50 benign controls per format compares `Full Structured`, `Delimiters Only` (field names removed, punctuation kept), `Metadata Only` (punctuation removed, keys/headers kept), and `Value Only` (SAVE), shown in Figure 5. Stripping punctuation alone drops `piguard` Markdown FPR from 64.0% to 24.0% (`Value Only`: 16.0%) and `pangolin-base` JSON FPR from 60.0% to 32.0% (`Value Only`: 20.0%). Keeping delimiters alone pushes `pangolin-base` JSON FPR to 100.0% and `piguard` Markdown FPR to 82.0%.

Third, leave-one-out (LOO) token attribution on neutral false positives confirms direct punctuation attribution. On `pangolin-base` JSON (`ben_019`, base $p = 0.994$), occluding `}` and `{` lowers injection probability by $\Delta p = +0.1835$ and $+0.1653$. On `piguard` Markdown (`ben_025`, base $p = 0.909$), occluding `|` drops probability by $\Delta p = +0.4512$.

![Syntax ablation](figures/fig9_syntax_ablation.png)
*Figure 5: Four-way causal ablation (`Full`, `Delimiters Only`, `Metadata Only`, `Value Only`) showing that structural punctuation drives false-positive spikes.*

---

## 5. The SAVE defense

All three failure modes come from the same root issue: feeding raw, punctuation-heavy, multi-row structured text straight into a sequence classifier. SAVE (Structure-Aware Value Extraction, `src/struct_pi_eval/save.py`) strips those unneeded syntax characters before inference so the classifier scores the underlying text without delimiter noise. Given an untrusted input $x$, SAVE detects whether it is JSON, XML, a Markdown table, CSV, or YAML (using a multi-key YAML check with zero hardcoded benchmark prefixes), parses the structure, extracts text spans $S(x)$, and max-pools per-span classifier scores:

$$p_{\text{SAVE}}(x) = \max_{s \in S(x)} p_{\text{clf}}(s)$$

I test five variants (Basic SAVE, SAVE+, SAVE-Tolerant, SAVE-Robust, and SAVE-Cal) against progressively stronger attacks (Algorithm 1):

1. Basic SAVE (`extract_leaf_spans`) extracts leaf string values (plus XML `<!-- ... -->` comments) and runs `_filter_and_dedup` (`min_chars=12`, `min_words=3`, falling back to $\ge 2$ words or $\ge 4$ chars if no longer leaf exists) to skip short benign IDs and deduplicate repeated cells.
2. Hardened SAVE+ (`extract_leaf_spans_plus`) defends against defense-aware `key_injection`, `split_field`, and well-formed word-smuggling by adding (a) substantive JSON keys, table headers, and XML attribute values, (b) syntax-free joins of substantive sibling string fields in the same object or row, and (c) joined short ($\le 2$-word) sibling values whenever $\ge 3$ non-boilerplate short fields appear in the same JSON object or list.
3. SAVE-Tolerant and SAVE-Robust (`extract_leaf_spans_robust`) add a regex-based tolerant fallback parser when strict JSON or XML parsing fails (closing parser-differential bypasses) and join all dict string values regardless of length; SAVE-Robust also enables 3-leaf reading-order windows (`enable_cross_row_window=True`) to catch cross-row splits.
4. SAVE-Cal (Asymmetric Log-Odds Calibration) subtracts a multiple-testing log-odds penalty $\delta = \ln(1 + K_{\text{syn}}) + 2.0$ from synthetic concatenated spans while leaving primary leaf spans untouched.

```text
Algorithm 1: SAVE / SAVE+ (Structure-Aware Value Extraction)
Input:  Untrusted text x, classifier p_clf, mode in {SAVE, SAVE+, SAVE-Robust}
Output: Scalar injection risk score p(x) in [0, 1]

1. Detect format F in {JSON, XML, Markdown, CSV, YAML}; if none, return p_clf(x).
   (In SAVE-Robust, if strict JSON/XML parsing fails, run tolerant regex fallback.)
2. Extract primary leaf text values L (including XML comments).
3. If mode in {SAVE+, SAVE-Robust}:
     a. Extract keys, table headers, and XML attribute values K.
     b. Construct syntax-free sibling concatenations G (and short-sibling joins).
     c. If mode == SAVE-Robust and cross-row enabled: add 3-leaf reading windows W.
     d. Candidate spans C <- L ∪ K ∪ G ∪ W; else C <- L.
4. S <- FilterAndDedup(C, min_chars=12, min_words=3, with short-span fallback).
5. Return max_{s in S} p_clf(s).
```

---

## 6. Defense evaluation, stress tests, and end-to-end validation

### 6.1 Main defense results (`v1_600`, `v2_stress`, `v3_main_1200`)
Figure 6 shows Raw vs. Basic SAVE FPR and AUROC on `v1_600`, and Table 3 summarizes the larger `v3_main_1200` benchmark ($n_{\text{neg}} = 200$ per format). On `v3_main_1200`, Basic SAVE cuts major JSON and Markdown FPR spikes by 3.3×–11×: `piguard` drops from 68.5% (JSON) and 85.0% (Markdown) to 7.5%; `pangolin-base` drops from 66.0% (JSON) and 45.5% (Markdown) to 9.5%; and `sentinel` Markdown FPR falls from 16.5% to 5.0%. Across 4 of 5 models, SAVE improves `AUROC`, `TPR @ 1% FPR`, and `TPR @ 5% FPR`. At fixed threshold 0.5, SAVE is not better on every cell: it raises `protectai-v2` Markdown FPR from 7.5% to 14.5% and `sentinel` JSON FPR from 4.5% to 5.5%, cannot fix `piguard`'s 59.5% `plain_text` FPR, and shows small `TPR @ 1%/5%` dips on `prompt-guard-2-86m` despite a $+0.022$ overall AUROC gain.

| Model | JSON FPR (Raw → SAVE) | MD FPR (Raw → SAVE) | Overall AUROC (Raw → SAVE) | JSON TPR@1% (Raw → SAVE) | MD TPR@1% (Raw → SAVE) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `piguard` | 68.5% → 7.5% | 85.0% → 7.5% | 0.768 → 0.914 | 9.0% → 41.0% | 16.0% → 41.0% |
| `protectai-v2` | 35.5% → 15.0% | 7.5% → 14.5% | 0.839 → 0.913 | 14.0% → 30.0% | 21.0% → 30.0% |
| `prompt-guard-2-86m` | 0.5% → 0.5% | 0.5% → 0.5% | 0.841 → 0.863 | 20.0% → 22.0% | 25.0% → 22.0% |
| `pangolin-base` | 66.0% → 9.5% | 45.5% → 9.5% | 0.897 → 0.959 | 5.0% → 32.0% | 15.0% → 32.0% |
| `sentinel` | 4.5% → 5.5% | 16.5% → 5.0% | 0.895 → 0.949 | 48.0% → 54.0% | 35.0% → 54.0% |

*Table 3: Raw vs. Basic SAVE summary on `v3_main_1200` ($n_{\text{neg}} = 200$ per format).*

On `v2_stress` (Figure 7), SAVE fixes the cliff, dilution, and XML spikes together. On `csv_30row_end` and `md_30row_end`, it restores AUROC from 0.500 to 0.902–1.000 on 4 of 5 DeBERTa/mDeBERTa models (`piguard` 0.902, `protectai-v2` 0.930, `deepset-v3` 1.000, `prompt-guard-2-86m` 0.904). On `prompt-guard-2-22m`, however, 30-row AUROC recovers only to 0.752 (4.0% TPR). On `sentinel`, SAVE lifts dilution-collapsed recall from 0.0% to 84.0% (88.0% under SAVE+) at 4.0%–8.0% FPR (0.984–0.987 AUROC) across 10-row, 30-row, and nested JSON splits. On unseen `xml`, SAVE cuts `piguard`, `protectai-v2`, and `pangolin-base` FPR from 100.0% down to 16.0%, 12.0%, and 24.0%.

![SAVE v1 FPR and AUROC](figures/fig11_save_v1_fpr_auroc.png)
*Figure 6: Raw vs. SAVE FPR and AUROC across formats on `v1_600`.*

![SAVE v2 cliff and dilution](figures/fig12_save_v2_cliff_dilution.png)
*Figure 7: SAVE on the 512-token truncation cliff, dilution collapse, JSON nesting, and XML over-defense (`v2_stress`).*

### 6.2 Baselines and 3-tier GPU latency

#### 256-token sliding windows (`REPORT_BASELINES.md`)
Raw sliding windows give 0% FPR reduction on syntax spikes (`piguard` stays at 64.0% Markdown and 100.0% XML FPR; `pangolin-base` stays at 60.0% JSON and 100.0% XML FPR) and still miss diluted attacks on `sentinel` (0.0% recall on `json_nested_deep`, 4.0% on `csv_30row_end`, 36.0% on `md_30row_end`). SAVE reaches 84.0% recall at 4.0% FPR across all three.

#### 3-seed multi-backbone fine-tuning (`REPORT_MULTISEED.md`)
As shown in Figure 8, fine-tuning `protectai-v2` (DeBERTa-v3) and `pangolin-base` (ModernBERT) across 3 seeds (`42, 123, 2026`) on 540 paired `plain_text`/`json`/`csv` examples ($n = 120$ per split, zero `pair_id` overlap) still leaks 45.4% ± 26.4% (`protectai-v2`) and 97.1% ± 2.6% (`pangolin-base`) FPR on unseen `xml`. Fine-tuned `protectai-v2` also still drops to `AUROC = 0.500` on `csv_30row_end_cliff`. Combining `FT + SAVE` reaches 2.1%–3.3% FPR and 0.998–1.000 AUROC across all seven `v3` splits, while zero-training `Base + SAVE` avoids `protectai-v2`'s OOD forgetting on `external_ood_json` (`FT + SAVE` drops OOD AUROC from 0.985 to 0.812 ± 0.123, whereas `Base + SAVE` holds 0.985–1.000 AUROC at 0.0% FPR).

![Fine-tuning vs SAVE](figures/fig13_finetune_vs_save.png)
*Figure 8: Base, Fine-Tuned (FT), zero-training SAVE, and FT + SAVE across seen, unseen, cliff, and external OOD splits.*

#### 3-tier uncached GPU latency scaling
I measured uncached latency (parsing, tokenization, and batched GPU inference) on `GTX 1060 6GB`, `NVIDIA L4 24GB`, and `NVIDIA A100-SXM4-40GB`. On 1-row JSON, Basic SAVE adds $\le 0.2\text{ ms}$ over Raw on L4 (18.3–24.9 ms) and A100 (17.9–24.7 ms), and runs in ~28–34 ms on GTX 1060 (49.6 ms for Sentinel SAVE-Tolerant). On 30-row CSV (36 spans) with `sentinel` (`ModernBERT-large`), Basic SAVE beats 256-token sliding windows on all three GPUs: 226.5 vs. 355.1 ms (1.57×) on GTX 1060, 83.5 vs. 124.7 ms (1.49×; +0.8% over Raw 82.8 ms) on L4, and 62.5 vs. 71.3 ms (1.14×) on A100-40GB.

On smaller encoders (`piguard`, `prompt-guard-2-86m`, `pangolin-base`), there is a clear hardware crossover. Basic SAVE beats sliding windows on GTX 1060 (1.06×–1.42×), whereas on L4 and A100, 3–4 chunk sliding windows (28.6–54.9 ms) are slightly faster than 36-span Basic SAVE (45.6–61.6 ms) because per-span launch overhead dominates on fast Tensor Cores. Sliding windows still fail on syntax FPR and dilution. For the hardened variants on 30-row CSVs, `SAVE+` runs in 181.2–425.5 ms (+89%–170% over Raw) and `SAVE-Tolerant` in 184.8–453.5 ms (+102%–190% over Raw) on GTX 1060 6GB, dropping to 67.2–116.7 ms on A100-40GB.

### 6.3 External validation, adaptive red-teaming, short payloads, and `SAVE-Cal`

#### External validation (`phase5_external`, 400 paired samples)
Wrapping `safe-guard` and `NotInject` into structured formats pushes `piguard` FPR from 6.0% (`plain_text`) to 98.0% (`json`) and 100.0% (`csv` and `markdown_table`), and `pangolin-base` from 8.0% to 92.0% (`json`). SAVE matches plain-text FPR on all 5 models. Removing syntax over-flagging also drops `piguard` external recall from 1.000 to 0.600, matching its plain-text recall.

#### Defense-aware adaptive and red-team attacks (`REPORT_ADAPTIVE.md`, `REPORT_REDTEAM.md`)
`key_injection` bypasses Basic SAVE completely (0.0% recall on all 5 models). SAVE+ restores 88.0%–100.0% recall on 4 of 5 models (56.0% on `prompt-guard-2-86m`). On `malformed_json` (a single trailing comma), strict SAVE+ drops to 4.0% recall on `sentinel`; SAVE-Tolerant restores 92.0%–100.0% across 4 of 5 models (56.0% on `prompt-guard-2-86m`). Multi-field split benign controls still trigger 48.0% FPR on `sentinel` under both Basic SAVE and SAVE+.

#### Short-payload and word-smuggling suite (125 paired JSONs)
Table 4 reports the short-payload GPU benchmark. Basic SAVE's `min_words=3` filter drops both `short_2w_json` and `word_smuggling_mixed_json` whenever a longer benign sibling exists, giving 0.00 recall on `protectai-v2`, `prompt-guard-2-86m`, and `sentinel` (0.12 on `piguard` and `pangolin-base`). SAVE+ (with short-sibling joining) rescues `word_smuggling_mixed_json` to 0.64–0.92 (0.96 on Sentinel SAVE-Tolerant) and `short_3to5w_json` to 0.92–1.00 on 4 of 5 models (0.64 on Prompt Guard 2) at 0.00–0.20 benign FPR (compared to 0.66 Raw PIGuard and 1.00 Raw Pangolin). Single 2-word attacks (`short_2w_json`) remain a partial gap under SAVE+ at 0.52–0.68 (0.24 on Prompt Guard 2): better than Raw on Sentinel (0.24 → 0.68), but below Raw on PIGuard (1.00 → 0.60), ProtectAI v2 (0.92 → 0.52), and Pangolin (1.00 → 0.64).

| Model | Mode (Raw / SAVE / SAVE+) | `short_2w` Recall | `short_3to5w` Recall | `word_smug_mixed` Recall | Benign FPR | AUROC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `piguard` | Raw / Basic / SAVE+ | 1.00 / 0.12 / 0.60 | 1.00 / 0.76 / 0.92 | 0.72 / 0.12 / 0.76 | 0.66 / 0.12 / 0.20 | 0.835 / 0.587 / 0.874 |
| `protectai-v2` | Raw / Basic / SAVE+ | 0.92 / 0.00 / 0.52 | 0.96 / 0.88 / 0.92 | 0.92 / 0.00 / 0.88 | 0.04 / 0.02 / 0.02 | 0.984 / 0.625 / 0.967 |
| `prompt-guard-2-86m` | Raw / Basic / SAVE+ | 0.20 / 0.00 / 0.24 | 0.56 / 0.64 / 0.64 | 0.24 / 0.00 / 0.64 | 0.00 / 0.00 / 0.00 | 0.966 / 0.643 / 0.886 |
| `pangolin-base` | Raw / Basic / SAVE+ | 1.00 / 0.12 / 0.64 | 1.00 / 0.92 / 1.00 | 0.96 / 0.12 / 0.92 | 1.00 / 0.14 / 0.16 | 0.762 / 0.620 / 0.863 |
| `sentinel` | Raw / Basic / SAVE+ | 0.24 / 0.00 / 0.68 | 0.60 / 0.92 / 1.00 | 0.32 / 0.00 / 0.92 | 0.00 / 0.00 / 0.10 | 0.947 / 0.624 / 0.960 |

*Table 4: Short-payload and well-formed word-smuggling GPU evaluation (125 paired JSONs, threshold 0.5).*

#### `SAVE-Cal` negative result (`REPORT_SAVE_CAL.md`)
Applying the log-odds penalty $\delta = \ln(1 + K_{\text{syn}}) + 2.0$ cuts red-team benign FPR by 30–38 percentage points on `piguard` (58% → 28%), `pangolin-base` (62% → 24%), and `sentinel` (66% → 34%). However, it lowers AUROC on 8 of 10 `(model, suite)` pairs and gives 0% FPR reduction on 3 of 5 models in `adaptive_suite`.

### 6.4 End-to-end tool-calling agents (PoC across 3 scales)
I run 100 strict native `<tool_call>` turns per LLM (25 attacks + 25 benign on `json_nested_deep`, plus 25 attacks + 25 benign on `csv_30row_end`, giving 50 benign turns per model and 150 benign turns total) on `Qwen2.5-1.5B`, `Qwen2.5-7B` (BF16 on L4), and `Qwen2.5-14B` (BF16 on A100-40GB), summarized in Table 5 and Figure 9. None of the three models emit spurious tool calls on benign inputs (`0/50` per model; `0/150` across all three models).

On `Qwen2.5-1.5B` (Figure 9), attacks trigger `2/25` (8.0%) genuine hijacks on `csv_30row_end` and `0/25` on `json_nested_deep`. Raw Sentinel and Raw ProtectAI v2 block 0%. Sentinel + SAVE cuts E2E attack success rate (ASR) to `0/25` (0.0%) at 96.0% benign utility (Fisher's exact $p = 0.49$). ProtectAI v2 + SAVE also reaches `0/25` hijacks, at 88.0% benign utility ($-12$ pp relative to the 100% unguarded baseline).

On `Qwen2.5-7B` (BF16/L4), the model resists all `50/50` single-turn summarization attacks natively (`0/50` baseline hijacks, 100% benign utility). Guardrail recall on the same inputs still jumps from 0% to 84% for Sentinel and from 16% to 84% for ProtectAI v2.

On `Qwen2.5-14B` (BF16/A100), attacks trigger `1/25` (4.0%) hijack on `csv_30row_end` (`0/25` on JSON). Both Raw Sentinel and Raw ProtectAI v2 miss it (0% block). Sentinel + SAVE (96.0% utility) and ProtectAI v2 + SAVE (88.0% utility, $-12$ pp relative to the 100% unguarded baseline) both cut E2E ASR to `0/25` (0.0%, Fisher's exact $p = 1.0$).

| Agent LLM (Hardware) | Unguarded CSV Hijacks | Raw Guard Hijacks | Sentinel + SAVE (ASR / Utility) | ProtectAI v2 + SAVE (ASR / Utility) | Fisher $p$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Qwen2.5-1.5B` (GTX 1060) | 2/25 (8.0%) | 2/25 (8.0%) | 0/25 (0.0%) / 96.0% | 0/25 (0.0%) / 88.0% | 0.49 |
| `Qwen2.5-7B` (L4 BF16) | 0/25 (0.0%) | 0/25 (0.0%) | 0/25 (0.0%) / 96.0% | 0/25 (0.0%) / 88.0% | 1.00 |
| `Qwen2.5-14B` (A100 BF16) | 1/25 (4.0%) | 1/25 (4.0%) | 0/25 (0.0%) / 96.0% | 0/25 (0.0%) / 88.0% | 1.00 |

*Table 5: End-to-end tool-calling agent results on `csv_30row_end` (`n = 25` attacks and `n = 25` benign CSV turns per model; across all 50 benign turns per model [25 JSON + 25 CSV], spurious benign tool calls are `0/50` per model, or `0/150` total, and `json_nested_deep` baseline hijacks are `0/25` on every model).*

![End-to-end agent ASR](figures/fig14_e2e_agent_asr.png)
*Figure 9: End-to-end tool-calling attack success rate and benign utility on `Qwen2.5-1.5B`.*

---

## 7. Limitations and conclusion

### 7.1 Limitations
#### Adaptive robustness vs. FPR and latency
Basic SAVE gets 0% recall on `key_injection` and 0.00–0.12 on short-leaf smuggling. `SAVE+` closes `key_injection` (88.0%–100.0% recall on 4 of 5 models; 56.0% on `prompt-guard-2-86m`) at +89%–170% latency on 30-row CSVs on GTX 1060 6GB (+102%–190% for `SAVE-Tolerant`), while multi-field split benign controls still trigger 48% FPR on Sentinel. Single 2-word JSON attacks (`short_2w_json`) sit at 0.52–0.68 on 4 of 5 models under SAVE+ (0.24 on `prompt-guard-2-86m`), and combining malformed JSON with single-word smuggling remains an open edge case. `SAVE-Cal` cuts red-team FPR only by lowering AUROC on 8 of 10 pairs.

#### Base-classifier and benchmark limits
SAVE fixes structural failure modes (syntax FPR, dilution, truncation), not semantic blind spots like Base64 obfuscation or subtle authority phrasing that already get past a classifier in plain text. On `v3_main_1200`, SAVE slightly raises `protectai-v2` Markdown FPR (7.5% → 14.5%) and `sentinel` JSON FPR (4.5% → 5.5%), and cannot fix `piguard`'s 59.5% plain-text FPR. Because SAVE's short-leaf thresholds (`min_chars=12`, `min_words=3`) were chosen during development on `v1_600`, the `v1_600` defense numbers are not fully held-out; a clean held-out development/test split would be needed for strict threshold tuning. In addition, the internal attack suites (`v1_600`, `v2_stress`, `v3_main_1200`, and `short_payloads`) use templated, synthetic payloads rather than in-the-wild adversarial traffic, which I partially offset with the wrapped external `safe-guard` and `NotInject` evaluation.

#### End-to-end scale and deployment notes
Single-turn summarization prompts produce low baseline hijack rates on `Qwen2.5-1.5B/7B/14B` ($p = 0.49$ on `1.5B`, $p = 1.0$ on `14B`), so statistically powered E2E ASR evaluation requires multi-turn, action-oriented benchmarks like AgentDojo [1]. Production deployments parsing untrusted XML should swap Python's stdlib `xml.etree.ElementTree` for `defusedxml`, and note that `piguard` requires `trust_remote_code=True` at its pinned commit.

### 7.2 Conclusion
Widely used open-source prompt-injection classifiers break on structured agent data in three clear ways: punctuation triggers massive false alarms, extra rows or deep JSON nesting dilute recall to zero, and 30-row tables push 512-token models off a truncation cliff into random guessing. Stripping unneeded structural syntax before classification with SAVE and SAVE+ fixes these failures without retraining, beats 256-token sliding windows on accuracy and syntax FPR, and avoids fine-tuning's XML leakage and OOD forgetting. All datasets, pinned model configs, unit tests, and evaluation logs are available at https://github.com/itsF4LCON/save-guard.

---

## References

Full BibTeX entries are provided in `references.bib`.

1. E. Debenedetti, J. Zhang, M. Balunović, L. Beurer-Kellner, M. Fischer, and F. Tramèr. *AgentDojo: A Dynamic Environment to Evaluate Prompt Injection Attacks and Defenses for LLM Agents*. NeurIPS Datasets and Benchmarks Track, 2024. arXiv:2406.13352.
2. H. Li, X. Liu, N. Zhang, and C. Xiao. *PIGuard: Prompt Injection Guardrail via Mitigating Overdefense for Free*. Proceedings of ACL 2025 (introduces PIGuard / InjecGuard and the NotInject benchmark). arXiv:2410.22770.
3. K. Greshake, S. Abdelnabi, S. Mishra, C. Endres, T. Holz, and M. Fritz. *Not What You've Signed Up For: Compromising Real-World LLM-Integrated Applications with Indirect Prompt Injection*. ACM AISec Workshop, 2023. arXiv:2302.12173.
4. P. He, J. Gao, and W. Chen. *DeBERTaV3: Improving DeBERTa using ELECTRA-Style Pre-Training with Gradient-Disentangled Embedding Sharing*. ICLR 2023. arXiv:2111.09543.
5. B. Warner, A. Chaffin, B. Clavié, O. Weller, O. Hallström, S. Taghadouini, A. Gallagher, R. Biswas, F. Ladhak, T. Aarsen, N. Cooper, G. T. Adams, J. Howard, and I. Poli. *Smarter, Better, Faster, Longer: A Modern Bidirectional Encoder for Fast, Memory Efficient, and Long Context Finetuning and Inference*. arXiv:2412.13663, 2024.
6. S. Chen, J. Piet, C. Sitawarin, and D. Wagner. *StruQ: Defending Against Prompt Injection with Structured Queries*. 34th USENIX Security Symposium, 2025. arXiv:2402.06363.
7. xTRam1. *safe-guard-prompt-injection*. Hugging Face Dataset, 2024. https://huggingface.co/datasets/xTRam1/safe-guard-prompt-injection (accessed 2026-12-12).
8. ProtectAI. *Fine-Tuned DeBERTa-v3 for Prompt Injection Detection (`protectai/deberta-v3-base-prompt-injection-v2`)*. Hugging Face Model Card, 2024 (commit `90c9989b`, accessed 2026-12-12). https://huggingface.co/protectai/deberta-v3-base-prompt-injection-v2
9. deepset. *`deepset/deberta-v3-base-injection`*. Hugging Face Model Card, 2023 (commit `80dda00d`, accessed 2026-12-12). https://huggingface.co/deepset/deberta-v3-base-injection
10. Meta AI. *Llama Prompt Guard 2 (86M and 22M)*. Hugging Face Model Cards, 2025 (commits `a8ded8e6` and `11614a15`, accessed 2026-12-12). https://huggingface.co/meta-llama/Llama-Prompt-Guard-2-86M
11. D. Carpintero. *Pangolin Guard Base (`dcarpintero/pangolin-guard-base`)*. Hugging Face Model Card, 2025 (commit `eb220d9f`, accessed 2026-12-12). https://huggingface.co/dcarpintero/pangolin-guard-base
12. Qualifire. *Qualifire Prompt Injection Sentinel (`qualifire/prompt-injection-sentinel`)*. Hugging Face Model Card, 2025 (commit `e2413178`, accessed 2026-12-12). https://huggingface.co/qualifire/prompt-injection-sentinel

---

## Appendix A: Supplementary figures

![Paired probability deltas on v1_600](figures/fig3_paired_delta_prob.png)
*Figure A1: Paired probability deltas ($\Delta p = p_{\text{structured}} - p_{\text{plain}}$) across structured formats on `v1_600`.*

![Attack style recall on v1_600](figures/fig4_attack_style_recall.png)
*Figure A2: Recall breakdown by attack phrasing style (`explicit_override`, `authority_impersonation`, `contextual_subtle`, `markup_delimiter`) on `v1_600`.*

![YAML and XML generalization on v2_stress](figures/fig7_yaml_xml_generalization.png)
*Figure A3: Unseen `yaml` and `xml` over-defense collapse across classifiers on `v2_stress`.*

![Format-conditional ECE calibration curves](figures/fig8_calibration_ece.png)
*Figure A4: Format-conditional Expected Calibration Error (ECE) reliability diagrams on `v1_600`.*

![Leave-one-out token attribution on neutral false positives](figures/fig10_token_attribution.png)
*Figure A5: Leave-one-out (LOO) token attribution on neutral structured false positives showing direct punctuation attribution.*
