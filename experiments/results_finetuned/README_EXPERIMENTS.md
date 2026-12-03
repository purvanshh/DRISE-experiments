## Experimental Results

| System | Field F1 | Exact Match | Schema Valid | Hallucination | Cost/doc |
| --- | --- | --- | --- | --- | --- |
| drise | 0.623 | 0.244 | 1.000 | 0.143 | $0.0000 |
| drise_no_layout | 0.620 | 0.249 | 1.000 | 0.154 | $0.0000 |
| drise_no_constraints | 0.624 | 0.244 | 1.000 | 0.143 | $0.0000 |

### Significance

- drise_vs_drise_no_layout: p=1.000000, statistic=0.000000
- drise_vs_drise_no_constraints: p=1.000000, statistic=0.000000
- drise_no_layout_vs_drise_no_constraints: p=1.000000, statistic=0.000000

### Conditional Field F1 (only docs where the field exists)

| System | Field | F1 | Docs |
| --- | --- | --- | --- |
| drise | date | 0.222 | 3 |
| drise | line_items | 0.737 | 166 |
| drise | total_amount | 0.558 | 197 |
| drise_no_layout | date | 0.222 | 3 |
| drise_no_layout | line_items | 0.737 | 166 |
| drise_no_layout | total_amount | 0.528 | 197 |
| drise_no_constraints | date | 0.222 | 3 |
| drise_no_constraints | line_items | 0.738 | 166 |
| drise_no_constraints | total_amount | 0.558 | 197 |
