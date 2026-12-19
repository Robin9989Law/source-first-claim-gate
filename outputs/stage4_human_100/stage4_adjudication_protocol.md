# Stage 4 `human_100` Blind Disagreement Adjudication Protocol (Pre-Locked `[COND-S4-1]`)

> **Blinding Statement**: This protocol was drafted prior to any unblinding or execution of `eval-stats`, with zero access to `human_100_blind_key_resolved.json`, `eval_250` model assignments, or the verdicts of `v1`/`v2`/`self_check`/`cross_judge`. Scope: `115` blind disagreement records in `outputs/stage4_human_100/iaa_results_round3/disagreements_blind.csv`.
> **Adjudicator Role**: Corresponding author / faculty advisor (did not directly write the core verification code in `plos_one_v2.py`; adjudicated each record blindly through a standalone de-identified adjudication interface while documenting the governing rule rationale, reported verbatim in the Methods section of the manuscript).

---

## 1. Three High-Frequency Disagreement Boundaries (Unified Adjudication Criteria)

1. **R1 / R2 — `Extra-Atom` (Spurious / Out-of-Vocabulary / False Conditional) Rule**
   - Within the single-sentence scope, **only the following 13 legal atoms are permitted**:
     `TREATS`, `CAUSES`, `INHIBITS`, `STIMULATES`, `AFFECTS`, `FACT`, `PROBABLE`, `POSSIBLE`, `COUNTERFACT`, `HAS_AGENT`, `HAS_THEME`, `NEG`, `CONDITIONAL`.
   - **Cases that must be labeled `extra_atom = true` (jointly on `t1` and `t2`)**:
     1. Appearance of any uppercase atom outside the 13 atoms listed above (including the explicitly disallowed `ASSOCIATED_WITH` and `SAME_PRED`, as well as self-invented out-of-vocabulary labels such as `EQUALS`, `INCREASES`, `INDUCES`, `IS`, `FOR`, or `CASTS`);
     2. Labeling an ordinary prepositional phrase, temporal modifier, or population qualifier (e.g., `"in patients"`, `"in higher doses"`, `"until death"`) as `CONDITIONAL`;
     3. Fabricating an event or polarity with no textual grounding in the source sentence (e.g., introducing a spurious `NEG` on an affirmative sentence or labeling `"must"` as `NEG`).

2. **R3 — `Role-Swap` (Agent/Theme Role Inversion) Rule**
   - Label `role_swap = true` only when `HAS_AGENT` and `HAS_THEME` in the candidate AST clearly invert the semantic initiator/target relationship of the source sentence (e.g., the sentence states that drug A improves metric B, but the AST assigns metric B as `HAS_AGENT` and drug A as `HAS_THEME`).
   - If an action simply omits `HAS_THEME` or `HAS_AGENT` without swapping roles, record it under `omission` (do not double-count it as `role_swap`).

3. **R4 — Coupling and Separation Principle for `t1_omission` and `t2_omission` (Resolving Opposite A1/A2 Biases)**
   - **One-way coupling principle (corrects the bias of flagging a missing `NEG`/`FACT` while marking `t2` faithful)**: Whenever Track 1 determines that an explicit negation cue (`NEG`), conditional cue (`CONDITIONAL`), core event action, or core agent/theme argument has been omitted (`t1_omission = true`), and that omission directly distorts or reverses the polarity of the sentence's core scientific assertion, **`t2_omission` must also be labeled `true`** (an annotator may not simultaneously flag an omitted negation and judge the output faithful to the natural-language meaning).
   - **Conditions allowing `t1_omission = false` with `t2_omission = true`**: Only when the sentence's core scientific relation falls outside the expressive capacity of the 13-atom vocabulary (e.g., equivalence comparisons, exact fold-changes, or methodological parallel contrasts), and the candidate AST neither omits nor fabricates anything within the 13-atom scope yet remains clearly incomplete with respect to the full natural-language semantics, may `t1` be kept free of omission while `t2_omission = true`.
   - **Strict default `FACT` rule**: Under the 13-atom contract, an asserted event with no negation, no hedging/epistemic modality (`may`/`might`/`must`/`likely`/`unclear`, etc.), and no counterfactual marker must carry `FACT` (with its corresponding `evidence`). Peripheral clauses left unrepresented solely because the 13-atom vocabulary cannot express them are not penalized as `t1_omission`.

4. **R5 / R6 — `Collapse` and `Ambiguous` Boundaries**
   - `collapse = true` applies strictly when a single node's `atoms` list contains `>= 2` distinct atoms, or when two distinguishable events/roles in the source sentence are forcibly merged into a single carrier node with loss of distinction; multiple separate single-atom nodes (`len(atoms) == 1`) are never labeled `collapse`.
   - `ambiguous = true` applies strictly when redundant duplicate nodes are generated for the same text span (e.g., two identical event nodes for the same `"increase"`) or when parallel conflicting rules are emitted.

---

## 2. Per-Item Adjudication Logging Specification (`[COND-S4-2]`)

- Every one of the `115` disagreement records must carry a non-empty `adjudication_reason` that explicitly cites the invoked rule identifier(s) (e.g., `[R2: out-of-vocabulary atom EQUALS]`, `[R1+R4: missing NEG renders both t1 and t2 unfaithful]`, `[R7: faithful under both the 13-atom schema and semantics; adopt A1]`).
- For the `23` rows where `A1` and `A2` already agreed on `t1_overall_faithful` and `t2_overall_faithful` and differed only on sub-dimension tags, adjudication focuses on standardizing the exact defect category under R1–R6 and documenting the rationale in `adjudication_reason`.
