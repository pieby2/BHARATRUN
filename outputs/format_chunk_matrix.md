# Patram 1.5 Format x Chunker Matrix

| Output Format | Chunker | Retriever | Chunks | Avg Chars | Parse s/pg | R@1 | R@3 | R@5 | MRR | NDCG@5 |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `tesseract_ocr` | `page_level` | `hybrid` | 10 | 793 | 0.9 | 0.708 | 1.000 | 1.000 | 0.969 | 0.977 |
| `tesseract_ocr` | `fixed_window` | `hybrid` | 18 | 485 | 0.9 | 0.396 | 0.854 | 1.000 | 0.745 | 0.809 |
| `tesseract_ocr` | `element_atomic` | `hybrid` | 18 | 485 | 0.9 | 0.396 | 0.854 | 1.000 | 0.745 | 0.809 |
| `plain_text` | `page_level` | `hybrid` | 10 | 929 | 23.3 | 0.771 | 1.000 | 1.000 | 1.000 | 1.000 |
| `plain_text` | `fixed_window` | `hybrid` | 22 | 477 | 23.3 | 0.396 | 0.948 | 1.000 | 0.760 | 0.821 |
| `plain_text` | `element_atomic` | `hybrid` | 22 | 477 | 23.3 | 0.396 | 0.948 | 1.000 | 0.760 | 0.821 |
| `markdown` | `page_level` | `hybrid` | 10 | 888 | 43.5 | 0.771 | 1.000 | 1.000 | 1.000 | 1.000 |
| `markdown` | `fixed_window` | `hybrid` | 21 | 475 | 43.5 | 0.396 | 0.917 | 1.000 | 0.740 | 0.806 |
| `markdown` | `element_atomic` | `hybrid` | 53 | 199 | 43.5 | 0.458 | 0.969 | 1.000 | 0.823 | 0.861 |
| `html` | `page_level` | `hybrid` | 10 | 1251 | 43.6 | 0.771 | 1.000 | 1.000 | 1.000 | 1.000 |
| `html` | `fixed_window` | `hybrid` | 26 | 542 | 43.6 | 0.521 | 0.948 | 1.000 | 0.844 | 0.874 |
| `html` | `element_atomic` | `hybrid` | 57 | 232 | 43.6 | 0.583 | 1.000 | 1.000 | 0.896 | 0.923 |
| `json_structured` | `page_level` | `hybrid` | 10 | 1783 | 42.3 | 0.771 | 1.000 | 1.000 | 1.000 | 1.000 |
| `json_structured` | `fixed_window` | `hybrid` | 39 | 530 | 42.3 | 0.583 | 1.000 | 1.000 | 0.885 | 0.914 |
| `json_structured` | `element_atomic` | `hybrid` | 40 | 351 | 42.3 | 0.521 | 0.969 | 1.000 | 0.865 | 0.892 |
