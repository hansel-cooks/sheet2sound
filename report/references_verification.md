# Reference reconstruction and verification (ARS citation-check, 2026-11-03)

The submitted report cites [1]–[10] in the text but its REFERENCES section is empty. Each
entry below was identified from its in-text context and verified by web lookup (DOI / index
records). **Items marked ⚠ are judgement calls the authors must confirm.**

| # | In-text use | Identified work | Verification |
|---|---|---|---|
| [1] | OMR as a sub-field; four-stage pipeline; handwriting still open; end-to-end systems | J. Calvo-Zaragoza, J. Hajič Jr., A. Pacha, "Understanding Optical Music Recognition," *ACM Computing Surveys*, 53(4), art. 77, 2020. doi:10.1145/3397499 | DOI agreed by arXiv 1908.03608 record and Univ. Alicante repository. ⚠ The phrase "traditionally decomposed into four stages" is the classic framing of Rebelo et al. 2012 ([9] below); if the authors meant that survey for [1], swap. |
| [2] | Classical staff detection: projections, run-length, skeleton/contour tracking, Hough | C. Dalitz, M. Droettboom, B. Pranzas, I. Fujinaga, "A comparative study of staff removal algorithms," *IEEE TPAMI*, 30(5):753–766, 2008. doi:10.1109/TPAMI.2007.70749 | Vol/pages from DBLP; DOI from a Springer-indexed reference list and the authors' hosted PDF. ⚠ DOI not seen on the IEEE Xplore page itself. |
| [3] | Camera-PrIMuS | J. Calvo-Zaragoza, D. Rizo, "Camera-PrIMuS: Neural end-to-end optical music recognition on realistic monophonic scores," *Proc. 19th ISMIR*, Paris, 2018, pp. 248–255. | DBLP / ISMIR anthology (pp. 248–255; Alicante repository lists 248–254). No DOI (ISMIR proceedings). |
| [3]* | DoReMi (the report reuses [3]) | E. Shatri, G. Fazekas, "DoReMi: First glance at a universal OMR dataset," *Proc. 3rd Int. Workshop on Reading Music Systems (WoRMS)*, 2021. arXiv:2107.07786 | arXiv record. ⚠ **Numbering error in the report: Camera-PrIMuS and DoReMi are both cited as [3].** Revised report gives DoReMi its own number. |
| [4] | Sheet Music Benchmark | J. C. Martinez-Sevilla et al., "Sheet Music Benchmark: Standardized Optical Music Recognition Evaluation," arXiv:2506.10488, 2025. | arXiv record. ⚠ Full author list to be copied from arXiv before submission. |
| [5] | MUSCIMA++ notation graph | J. Hajič Jr., P. Pecina, "The MUSCIMA++ dataset for handwritten optical music recognition," *Proc. 14th ICDAR*, Kyoto, 2017, pp. 39–46. doi:10.1109/ICDAR.2017.16 | DBLP + OpenAIRE agree. (We use MUSCIMA++ v2.0 from github.com/OMR-Research/muscima-pp.) |
| [6] | **Not cited anywhere in the text.** | — | ⚠ Gap in numbering. Revised report renumbers sequentially. |
| [7] | Camera-based, stave-aware monophonic OMR | Y. Liu, R. Wu, Y. Wu, L. Luo, W. Xu, "A stave-aware optical music recognition on monophonic scores for camera-based scenarios," *Applied Sciences*, 13(16):9360, 2023. doi:10.3390/app13169360 | MDPI / DOAJ records. |
| [8] | CNN pixel classification for staff detection/removal | J. Calvo-Zaragoza, A. Pertusa, J. Oncina, "Staff-line detection and removal using a convolutional neural network," *Machine Vision and Applications*, 28(5–6):665–674, 2017. doi:10.1007/s00138-017-0844-4 | Springer DOI + Alicante repository. |
| [9] | Hough as a classical staff method (with [2]) | A. Rebelo, I. Fujinaga, F. Paszkiewicz, A. R. S. Marcal, C. Guedes, J. S. Cardoso, "Optical music recognition: State-of-the-art and open issues," *Int. J. Multimedia Information Retrieval*, 1:173–190, 2012. doi:10.1007/s13735-012-0004-6 | Repository records + Springer page. ⚠ No single canonical "Hough staff detection" paper could be identified; this survey reviews Hough-based staff detection among the classical methods. Authors should confirm what they meant by [9]. |
| [10] | HOG | N. Dalal, B. Triggs, "Histograms of oriented gradients for human detection," *Proc. IEEE CVPR*, 2005, vol. 1, pp. 886–893. doi:10.1109/CVPR.2005.177 | Catalog records. |
| new | CVC-MUSCIMA (dataset used, not cited in original) | A. Fornés, A. Dutta, A. Gordo, J. Lladós, "CVC-MUSCIMA: a ground truth of handwritten music score images for writer identification and staff removal," *IJDAR*, 15(3):243–251, 2012. doi:10.1007/s10032-011-0168-2 | Springer DOI. |
| new | HOMUS (dataset used, not cited in original) | J. Calvo-Zaragoza, J. Oncina, "Recognition of pen-based music notation: The HOMUS dataset," *Proc. 22nd ICPR*, Stockholm, 2014, pp. 3038–3043. doi:10.1109/ICPR.2014.524 | IEEE record + researchr BibTeX. |

Software cited in the method (OpenCV, scikit-image, scikit-learn, pretty_midi, FluidSynth,
GeneralUser GS) is credited in the Experimental Setup text with versions, not as references.
