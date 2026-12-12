# SAVE-Guard: Diagnosing and Mitigating Prompt Injection Failures in Structured Data

**Author:** Ran Geerts 
**Affiliation:** Independent Researcher  
**Contact:** rangeerts@proton.me 
**Code & Data:** https://github.com/itsF4LCON/save-guard

---

## Abstract
<!-- Write this section LAST. Target: 150–200 words. -->
[TODO: Summarize the structured-data prompt injection problem, the benchmark, mechanistic findings, the SAVE defense, and key caveats/limitations.]

---

## 1. Introduction
<!-- Motivation, problem statement, and bulleted list of contributions in single-author voice ("I", "this paper"). -->
[TODO]

---

## 2. Related Work
<!-- Group into 3 short subsections: Prompt Injection Benchmarks, Guardrail Classifiers, and Defense Paradigms. -->

### 2.1 Prompt Injection Attacks and Benchmarks
[TODO — flag references with [CITE: NotInject], [CITE: AgentDojo], etc.]

### 2.2 Prompt-Injection Classifiers
[TODO — flag references with [CITE: DeBERTa-v3], [CITE: ModernBERT], [CITE: PIGuard], [CITE: Prompt Guard 2], etc.]

### 2.3 Defenses Against Prompt Injection
[TODO]

---

## 3. Threat Model, Benchmarks, and Evaluation Setup
<!-- START HERE -->

### 3.1 Threat Model
I consider an LLM-based agent that ingests untrusted structured data such as JSON objects, CSV tables, Markdown tables, YAML or XML returned by external tools, APIs, or databases. The adversary controls one or more fields inside this untrusted payload and aims to trigger an unauthorized agentic action including data exfiltration, destructive tool execution or parameter hijacking, without modifying the system prompt or user query [CITE: AgentDojo].

Across all experiments in this paper, the adversary is restricted to black-box, no-gradient access to the guard model. White-box gradient attacks on transformer weights are out of scope because SAVE operates strictly under structural pre-processor rather tan a robust model architecture. Regarding the defense itself, I evaluate two attacker tiers:

1. **Defense-oblivious adversary*:*

2. **White-box adaptive adversary:**

### 3.2 Datasets
<!-- Map to dataset_v1_600.json, dataset_v2_stress.json, dataset_v3_main_1200.json, dataset_short_payloads.json -->
[TODO]

### 3.3 Models, Hardware, and Metrics
<!-- Include configs/models.json, NVIDIA GTX 1060 6GB, AUROC, TPR@1%FPR, bootstrap CIs, McNemar's test -->
[TODO]

---

## 4. Empirical Failure Modes and Mechanistic Diagnosis

### 4.1 Baseline Failures Across Formats and Strata
[TODO]

![FPR by stratum and format](../results/v1_600/figures/fig1_fpr_stratum_format.png)
*Figure 1: [TODO: Caption]*

![AUROC and TPR@1%FPR heatmap](../results/v1_600/figures/fig2_auroc_tpr1fpr_heatmap.png)
*Figure 2: [TODO: Caption]*

### 4.2 Structural Stress Tests
[TODO]

![Dilution and truncation cliff](../results/v2_stress/figures/fig5_dilution_truncation_cliff.png)
*Figure 3: [TODO: Caption]*

![JSON nesting collapse](../results/v2_stress/figures/fig6_json_nesting_collapse.png)
*Figure 4: [TODO: Caption]*

### 4.3 Mechanistic Diagnosis
[TODO: Calibration, syntax ablation, and leave-one-out token attribution.]

![Syntax ablation](../results/phase3_mechanistic/figures/fig9_syntax_ablation.png)
*Figure 5: [TODO: Caption]*

---

## 5. The SAVE Defense
<!-- Describe Basic SAVE, SAVE+, SAVE-Robust, and SAVE-Cal from src/struct_pi_eval/save.py -->
[TODO]

```text
Algorithm 1: SAVE (Structure-Aware Value Extraction)
[TODO: Add concise pseudocode here]
```

---

## 6. Defense Evaluation, Stress Tests, and End-to-End Validation

### 6.1 Main Defense Results (v1 & v2)
[TODO]

![SAVE v1 FPR and AUROC](../results/phase4_save/figures/fig11_save_v1_fpr_auroc.png)
*Figure 6: [TODO: Caption]*

![SAVE v2 cliff and dilution](../results/phase4_save/figures/fig12_save_v2_cliff_dilution.png)
*Figure 7: [TODO: Caption]*

### 6.2 Comparison to Baselines and Latency
<!-- Sliding window, fine-tuning (including multi-seed), and latency overhead -->
[TODO]

![Fine-tuning vs SAVE](../results/milestone2_finetune/fig13_finetune_vs_save.png)
*Figure 8: [TODO: Caption]*

### 6.3 External Validation, Adaptive Red-Teaming, and Negative Results
<!-- External validation, adaptive attacks, short payloads, SAVE-Cal negative result -->
[TODO]

### 6.4 End-to-End Agent Validation (PoC)
[TODO]

![End-to-end agent ASR](../results/milestone4_e2e_agent/fig14_e2e_agent_asr.png)
*Figure 9: [TODO: Caption]*

---

## 7. Limitations, Discussion, and Conclusion
<!-- Honest accounting of every negative result, utility tradeoff, PoC scale, and future work -->
[TODO]

---

## References
<!-- Replace [CITE: ...] tags with numbered or author-year citations here -->
1. [TODO]

---

## Appendix A: Additional Figures and Tables
<!-- Place fig3, fig4, fig7, fig8, fig10 and full per-model CSV tables here -->
[TODO]
