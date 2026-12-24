# Benchmark

<!-- table engines -->
| Engine | Version | Licence of the weights |
| --- | --- | --- |
| **Netra** | first weights, proved build | Apache 2.0 |
| Indra Tiny | indra-ocr 1.3.1, models v1 | Apache 2.0 |
| Indra | indra-ocr 1.3.1, models v1.2.0 | Modified OpenRAIL-M |
| OCRia-nano-1 | models 1.0.1 in LiteParse 2.22.0 | Modified OpenRAIL |
| OCRia-nano-1.5 | models 1.5.2 in LiteParse 2.26.0 | Modified OpenRAIL |
| Tesseract | 5.5.6, tessdata_fast | Apache 2.0 |
| PP-OCRv6 tiny | RapidOCR 3.10.1 with ONNX Runtime | Apache 2.0 |
| PP-OCRv6 small | RapidOCR 3.10.1 with OpenVINO | Apache 2.0 |
<!-- end -->
<!-- table speed -->
| Engine | Median ms a page | 90th percentile ms | Pages/s, 1 core | Pages/s, 2 cores | Pages/s, 4 cores | Scaling to 4 | Peak MB a worker |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Netra** | 183 | 328 | 4.61 | 9.18 | 16.14 | 88% | 55 |
| Indra Tiny | 698 | 1383 | 1.24 | 2.64 | 4.51 | 91% | 426 |
| Indra | 734 | 1296 | 1.27 | 2.44 | 4.24 | 84% | 758 |
| Tesseract | 820 | 1683 | 1.13 | 1.96 | 3.62 | 80% | 115 |
| OCRia-nano-1 | 1100 | 1478 | 0.88 | 1.59 | 3.18 | 90% | 619 |
| PP-OCRv6 tiny | 1484 | 2727 | 0.62 | 1.09 | 2.06 | 83% | 605 |
| OCRia-nano-1.5 | 2442 | 4030 | 0.39 | 0.74 | 1.53 | 99% | 891 |
| PP-OCRv6 small | 5179 | 11437 | 0.17 | 0.34 | 0.59 | 87% | 1981 |
<!-- end -->
<!-- table omnidoc -->
| Engine | Edit distance | Blocks as cut | With a margin | All characters pooled | Left empty |
| --- | ---: | ---: | ---: | ---: | ---: |
| OCRia-nano-1.5 | 0.056 (0.043 to 0.071) | 0.056 |  | 0.016 | 61 |
| PP-OCRv6 tiny | 0.068 (0.053 to 0.086) | 0.068 |  | 0.015 | 87 |
| OCRia-nano-1 | 0.070 (0.055 to 0.088) | 0.070 |  | 0.018 | 61 |
| Tesseract | 0.090 (0.072 to 0.108) | 0.092 | 0.090 | 0.020 | 11 |
| **Netra** | 0.111 (0.093 to 0.130) | 0.111 |  | 0.024 | 50 |
| Indra | 0.304 (0.268 to 0.339) | 0.304 |  | 0.026 | 274 |
| Indra Tiny | 0.305 (0.268 to 0.342) | 0.305 |  | 0.023 | 274 |
<!-- end -->
<!-- table bhl -->
| Engine | All pages | English | French | German | Latin |
| --- | ---: | ---: | ---: | ---: | ---: |
| OCRia-nano-1.5 | 4.6 (3.0 to 6.7) | 5.2 (2.3 to 8.8) | 3.6 (2.1 to 5.1) | 5.6 (2.2 to 12.6) | 11.2 (6.5 to 21.2) |
| Indra | 5.0 (3.6 to 6.7) | 6.3 (4.0 to 9.3) | 3.3 (1.7 to 5.3) | 5.0 (1.9 to 10.8) | 11.9 (6.8 to 22.2) |
| OCRia-nano-1 | 5.3 (3.9 to 7.1) | 6.2 (3.3 to 9.3) | 4.2 (2.6 to 5.9) | 5.7 (2.0 to 12.4) | 13.3 (8.2 to 23.5) |
| Indra Tiny | 5.7 (4.1 to 7.7) | 6.7 (4.0 to 9.9) | 4.6 (2.4 to 7.0) | 5.3 (2.1 to 11.2) | 13.6 (8.0 to 24.4) |
| Tesseract | 6.4 (5.2 to 7.9) | 7.3 (5.3 to 9.6) | 5.5 (3.7 to 7.3) | 4.4 (1.4 to 10.5) | 17.3 (11.6 to 30.4) |
<!-- end -->
<!-- table olmocr -->
| Engine | Old scans | Long tiny text | Several columns | Headers and footers left out |
| --- | ---: | ---: | ---: | ---: |
<!-- end -->
