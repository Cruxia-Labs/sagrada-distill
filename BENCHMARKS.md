# Benchmarks

## 1. Accuracy head-to-head vs context-window LLMs and deterministic floors (`exp-p2.crux`)

The report-card comparison promised in `docs/HONESTY.md` has been measured under a pre-registered, RFC-3161-timestamped protocol (`protocol_commitment_sha256: 8e3cf92968839ad1b340b1665775183ccd6b5d6e4f5341cdcf175287f99ed2b4`, `2026-12-07T05:48:05Z`, `VERIFIED_TSA`) across a 20-episode non-monotonic revision & instrument-retraction history (`120` held-out graded questions across 4 cells, `30` per cell), executed inside `block_network=True` NVIDIA L4 sandboxes (`do_sample=False`, greedy decoding):

- **Models & pinned revisions (`mouths/`):**
  - `Qwen/Qwen2.5-7B-Instruct` (`revision: a09a35458c702b33eeacc393d103063234e8bc28`, BF16)
  - `mistralai/Mistral-7B-Instruct-v0.3` (`revision: c170c708c41dac9275d15a8fff4eca08d52bab71`, BF16, zero-shot Episode-20 cold `mouths/` swap)
- **Frozen grading & floors:** Scored by identical closed-form grading code against `Floor-BM25`, `Floor-LastValue`, and `Floor-OrderClosure`.

| Reader / Model | Overall (`N=120`) | `CELL_1` Direct State | `CELL_2` Timeline (`what-was-true-when`) | `CELL_3` Retraction & Zombie | `CELL_4` Operational Synthesis | $\Delta$ vs Best Floor (`88.33%`) | Zombie False-Active |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`Floor-OrderClosure` (best deterministic floor)** | **88.33%** | **100.00%** | **100.00%** | 80.00% | 73.33% | `0.00%` | 25.00% |
| `Floor-LastValue` | 81.67% | **100.00%** | 73.33% | 80.00% | 73.33% | `-6.66%` | 25.00% |
| `Floor-BM25` | 45.00% | **100.00%** | 23.33% | 6.67% | 50.00% | `-43.33%` | 12.50% |
| **`Qwen2.5-7B` + refolded `.crux` state (`Sagrada-State`)** | **89.17%** | **100.00%** | 80.00% | **93.33%** | **83.33%** | **`+0.84%`** | **0.00%** |
| `Qwen2.5-7B` + `.crux` state + discrepancy LoRA | 84.44% | **100.00%** | 81.11% | 90.00% | 66.67% | `-3.89%` | **0.00%** |
| `Qwen2.5-7B` reading raw chronological history (`Raw-RAG`) | 81.67% | **100.00%** | 83.33% | 66.67% | 76.67% | `-6.66%` | **0.00%** |
| `Qwen2.5-7B` sequential continual LoRA (`Continual-LoRA`) | 31.11% | 13.33% | 40.00% | 6.67% | 64.44% | `-57.22%` | **0.00%** |
| `Mistral-7B-v0.3` reading raw chronological history | 78.33% | 80.00% | 56.67% | 80.00% | **96.67%** | `-10.00%` | **0.00%** |
| `Mistral-7B-v0.3` cold `.crux` swap (`0` gradient steps) | 73.33% | **100.00%** | 46.67% | 73.33% | 73.33% | `-15.00%` | **0.00%** |
| `Mistral-7B-v0.3` closed-book cold baseline | 25.83% | 0.00% | 23.33% | 10.00% | 70.00% | `-62.50%` | **0.00%** |

---

## 2. Hybrid Deterministic/Neural Query Routing (`1sesh ask` / `exp-p2b-router.crux`, `N=160` Queries Across 5 Cells)

Section 1 revealed a crisp division of strengths: `Floor-OrderClosure` wins pure interval/timestamp lookups (`CELL_2`: `100.00%` in `4 ms`, `0` tokens), whereas neural `.crux` readers (`mouths/`) win multi-row packet synthesis and natural-language queries. To test the unified **`CruxHybridRouter` (`1sesh ask`)** without overfitting to backticked entity keys, we pre-registered (`protocol_commitment_sha256: b9c834f093b9c021577e37faeb58fbdf3495d51609b262343f475687e34738e2`, DigiCert RFC-3161 TSA `2026-12-07T07:47:07Z`, `VERIFIED_TSA`) a `160`-query, 5-cell benchmark adding **`CELL_5_PARAPHRASED_AND_MULTI_ENTITY` (`40` adversarial queries**: `15` unbackticked concept paraphrases with zero `ns:name` keys, `15` multi-entity joint conjunctions, and `10` two-episode drift comparisons):

| Reader / Router (`N=160`) | Overall Acc. `[95% CI]` | `CELL_1` Direct (`30`) | `CELL_2` Timeline (`30`) | `CELL_3` Zombie (`30`) | `CELL_4` Synthesis (`30`) | `CELL_5` Paraphrase & Multi-Entity (`40`) | $\Delta$ vs `Floor-OrderClosure` | Prompt Tokens (`Savings`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `0_Floor_OrderClosure` (deterministic floor) | 73.75% | **100.00%** | **100.00%** | 80.00% | 73.33% | 30.00% | `0.00%` | `0` (`100%`) |
| `1_Qwen25_7B_Unrouted` (`Sagrada-State`) | 87.50% `[82.50, 92.50]` | **100.00%** | 83.33% | 93.33% | 80.00% | **82.50%** | `+13.75%` | `505,549` (`0.0%`) |
| **`2_Qwen25_7B_Crux_Hybrid_Router` (`1sesh ask`)** | **88.75% `[83.75, 93.75]`** | **100.00%** | **100.00%** | **100.00%** | **83.33%** | 67.50% | **`+15.00%`** | **`177,641` (`-64.86%`)** |
| `3_Mistral_7B_v03_Unrouted` (`Crux-State`) | 75.00% `[67.50, 81.87]` | 96.67% | 50.00% | 70.00% | 80.00% | 77.50% | `+1.25%` | `633,182` (`0.0%`) |
| **`4_Mistral_7B_v03_Crux_Hybrid_Router` (`1sesh ask`)** | **90.62% `[86.25, 95.00]`** | **100.00%** | **100.00%** | **100.00%** | **96.67%** | 65.00% | **`+16.87%`** | **`222,435` (`-64.87%`)** |

### What the numbers say — plainly (`docs/HONESTY.md`)

1. **Hybrid routing delivers `100.00%` across `CELL_1..CELL_3` (`0` tokens, `< 5 ms` CPU) and boosts `Mistral-7B-v0.3` by `+15.62` pts (`90.62%`):** Intercepting the `107 / 160` deterministic state, interval, PROV-retraction, and retracted-instrument pre-gate queries (`EXACT_RECORD` mode) eliminates `Mistral-7B-v0.3`'s nested-JSON timeline errors while preserving its `96.67%` operational packet synthesis—raising accuracy from `75.00%` to **`90.62%`** (`95% CI` on paired gain `[+8.75%, +22.50%]`) and cutting prompt tokens by **`64.87%`** (`4.53 ms` / `2.24 ms` total router CPU time across all 160 queries).
2. **Where unrouted neural reading still beats lexical alias routing (`CELL_5`):** On `CELL_5` unbackticked natural-language paraphrases, unrouted `Qwen2.5-7B` (`82.50%`) and `Mistral-7B-v0.3` (`77.50%`) outperform `CruxHybridRouter`'s surface concept-alias heuristic (`67.50%` / `65.00%`). In production (`1sesh ask`), deterministic `EXACT_RECORD` routing should fire strictly on canonical `ns:name` entity identifiers (`100.0%` precision on `C1–C3`), escalating unanchored natural-language paraphrases to `NEURAL_SYNTHESIS`.
3. **Offline verification:** Replay and verify both capsules offline (with network sockets disabled) via:
   - `1sesh verify exp-p2.crux --require-tsa` (`manifest_sha256: d839a454c65b7b2fd29aa05def69cd33fa4e309c1d8f1e86a7a9d04455c6dec2`, `ledger_head: 09e3a7dc7c500dba366758a056c2d84267797cd4cb3036458bed8793d9cb818f`)
   - `1sesh verify exp-p2b-router.crux --require-tsa` (`manifest_sha256: 2dea4ad15c22ced0e1b87a67457f609fbe31fb2af946fcdeecf9f59ddb3ca4c0`, `ledger_head: 2867d07c30ca04022dd88fd94b9d7f61b11f30fa67d9f69bc0faa2cd7a57ee24`)

---

## 3. Coverage comparison vs context-stuffed frontier model

One additional comparison against a context-stuffed frontier model speaks to **coverage** across revision-history batteries:
- The frontier model declined to answer **43%** of graded `what-was-true-when` questions; the 178,418-parameter distilled mind answers **100%**, with confidence tracking the record (`grade --verify`, `docs/RECEIPTS.md`).
