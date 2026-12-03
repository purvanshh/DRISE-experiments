## Experimental Results

| System | Field F1 | Exact Match | Schema Valid | Hallucination | Cost/doc |
| --- | --- | --- | --- | --- | --- |
| drise | 0.576 | 0.060 | 1.000 | 0.168 | $0.0000 |

### Conditional Field F1 (only docs where the field exists)

| System | Field | F1 | Docs |
| --- | --- | --- | --- |
| drise | date | 0.222 | 3 |
| drise | line_items | 0.737 | 166 |
| drise | total_amount | 0.173 | 197 |
