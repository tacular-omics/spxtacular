---
title: 'spxtacular: A chainable Python library for mass spectrum processing'
tags:
  - 'Python'
  - 'mass spectrometry'
  - 'deconvolution'
  - 'visualization'
  - 'bioinformatics'
  - 'proteomics'
authors:
  - name:
      given-names: 'Patrick T.'
      surname: 'Garrett'
    orcid: 0000-0002-8434-9693
    email: pgarrett@scripps.edu
    affiliation: 1
  - name:
      given-names: 'John R.'
      surname: 'Yates'
      suffix: 'III'
    orcid: 0000-0001-5267-1672
    email: jyates@scripps.edu
    corresponding: true
    affiliation: 1
affiliations:
  - name: 'The Scripps Research Institute, La Jolla, CA 92037, USA'
    index: 1
date: '2 December 2026'
bibliography: paper.bib
---

# Summary

spxtacular is a Python library for processing, analyzing and plotting mass spectra (\autoref{fig:abstract}). A mass spectrometer records a spectrum as a list of peaks. Each peak has a mass-to-charge ratio (m/z), an intensity and sometimes instrument-specific values such as ion mobility. Identifying or measuring molecules from a spectrum takes several steps, such as removing noise, grouping the peaks that come from one ion and matching peaks to the fragments predicted for a candidate molecule. spxtacular reads spectra from instrument files, open formats or public repositories and runs these steps as one chain, so users can inspect or plot the result of every step. Proteomics researchers can use it to test whether a proposed peptide (a protein fragment) explains a spectrum, find which amino acids carry chemical modifications and make publication figures.

![The spxtacular workflow on one public spectrum (peptide VLHPLEGAVVIIFK). Each panel is headed by the method call that produced it: the spectrum as fetched, after denoising, after deconvolution, after conversion to neutral masses and merging of the ions seen at two charge states, and after scoring against the b and y fragment ions from `peptacular`. The code block reproduces the pipeline. USI: `mzspec:PXD000561:Adult_Frontalcortex_bRP_Elite_85_f09:scan:17555`.\label{fig:abstract}](figures/workflow.png)

# Statement of need

Mass spectrometry search and quantification pipelines process spectra in bulk and output tables of identifications and abundances. They hide the spectrum-level steps that decide whether a result holds up, such as centroiding, charge assignment and fragment matching. Mass spectrometry researchers regularly need to inspect individual spectra to verify ambiguous or key identifications, diagnose why a pipeline missed or mis-scored a spectrum, or prepare annotated figures for publication. Each of these tasks requires running those processing steps on a single spectrum and inspecting the output. Existing Python libraries cover parts of this workflow, but their spectrum models drop per-peak metadata such as charge and ion mobility between steps. spxtacular takes a spectrum from a vendor file to an annotated figure in one library. It serves mass spectrometry researchers examining individual spectra and developers building Python proteomics tools or interactive viewers.

# State of the field

Five Python packages overlap with spxtacular's scope:

* `Pyteomics` [@levitsky2019pyteomics] focuses on file parsers and peptide-level utilities rather than spectrum processing.
* `pyOpenMS` [@rost2014pyopenms] offers a broader data model and collection of mass spectrometry algorithms.
* `ms_deisotope` [@msdeisotope] specializes in averagine-based [@senko1995averagine] deisotoping and charge-state deconvolution.
* `matchms` [@huber2020matchms] targets composable spectrum processing and similarity calculations.
* `spectrum_utils` [@bittremieux2023spectrumutils] handles spectrum processing, annotation and plotting.

Covering the whole workflow in Python therefore means either building on the C++ `OpenMS` framework through `pyOpenMS` or chaining several smaller packages. Chaining packages means converting between spectrum objects and re-attaching peak metadata that the next tool cannot store. Building a separate package rather than contributing to an existing one came down to implementation and data models. `pyOpenMS` and `ms_deisotope` rely on compiled extensions for practical speed. The spectrum models in `matchms` and `spectrum_utils` do not track processing state or per-peak fields such as charge and ion mobility, which spxtacular carries from deconvolution through neutral-mass conversion and annotation. spxtacular keeps processing state and per-peak metadata attached at every stage, and has no compiled extensions of its own. It ships as one platform-independent wheel on top of `NumPy`, so it installs with no build step and runs in a web browser through `Pyodide`, which is how the `Spectra` web viewer uses it.

# Software design

The core `Spectrum` class stores m/z, intensity and optional peak metadata in parallel `NumPy` arrays rather than per-peak objects. This layout enables vectorized operations and interoperability with `NumPy` [@harris2020numpy] and `pandas` [@mckinney2010pandas]. The tradeoff is that the library must keep all arrays aligned whenever peaks are filtered or modified. Processing methods return a new `Spectrum` by default, with an option to modify the input in place, since each copy duplicates every peak array. A `SpectrumType` value records whether a spectrum is profile, centroid or deconvoluted. One class with a state value keeps method chaining simple across stages, but invalid operations fail at run time rather than in a type checker, as they would with separate classes per stage. The companion package `tacular` [@tacular] supplies physical constants, element data and isobaric-tag definitions, keeping the core library focused on spectrum processing. Its other required dependencies are `NumPy`, `pandas`, `Plotly`, `peptacular` and `paftacular`; the mzML, Bruker and Thermo readers, `Matplotlib`, `numba` and the converters are optional extras.

## Figures

Plotting in spxtacular separates figure layout from rendering, so a single call can render the same layout in either `Plotly` [@plotly2015] or `Matplotlib` [@hunter2007matplotlib]. Sharing one layout layer keeps figures consistent across backends but limits plots to features both libraries support. Supported views cover stick, mirror, fragment-annotated, mass-error, sequence-coverage, faceted, extracted-ion chromatogram and reporter-ion plots, and spxtacular can combine them into lettered multi-panel grids. Style presets adjust fonts, line weights and figure widths for journals, screens and slides. For finer control, stick and annotated plots draw from a `pandas` DataFrame with one row per peak. Each row holds peak values like m/z and intensity alongside visual properties like color and label text. Users can edit any row and redraw the figure, or pass in their own DataFrame.

## Deconvolution

Isotope-cluster detection follows THRASH's greedy, seed-by-seed selection [@horn2000thrash] rather than MS-Deconv's graph-based global selection [@liu2010msdeconv]. Each iteration seeds on the most intense unassigned peak and, for each charge in a user-set range, predicts an isotope envelope from an analyte-specific average composition with a BRAIN-style recurrence [@dittwald2014brain]. Built-in models cover peptides, glycans, lipids, DNA and RNA, and users can define their own. spxtacular aligns the seed to the envelope's apex, matches the remaining isotopes to observed peaks, and scores each charge with the Bhattacharyya coefficient against the full predicted envelope, penalizing missing and excess intensity. Aligning at the apex rather than the first isotope lets the algorithm infer the monoisotopic m/z when that peak is absent. Scoring one seed at a time traces every assignment to a single seed and score, but resolves crowded regions locally rather than through a global joint fit.

## Scoring

spxtacular scores a peptide against a spectrum by matching its theoretical fragment ions to observed peaks. From those matches it reports the fraction of ions matched, the fraction of spectrum intensity they explain, the longest consecutive run within one ion series and the mean absolute mass error. It also computes a binomial score, the −log~10~ probability that at least that many observed peaks fall within the fragment tolerance windows by chance; a hyperscore; and, given predicted fragment intensities, the normalized spectral contrast angle [@toprak2014spectralangle]. The hyperscore is the log~10~ of the summed matched intensity times the factorial of the matched-ion count in each series, following `X!Tandem` [@craig2004tandem] but weighting every theoretical ion equally. This removes the need for a fragmentation model, though the values differ from search-engine hyperscores. For spectrum-to-spectrum comparison, spxtacular implements cosine, modified-cosine [@watrous2012networking] and spectral-entropy [@li2021entropy] similarity. For modified peptides, spxtacular also localizes modification sites with the Ascore method [@beausoleil2006ascore], computing the chance of a random fragment match from the actual fragment tolerance instead of a fixed low-resolution value.

## Reporter-ion quantification

Isobaric labels such as tandem mass tags (TMT [@thompson2003tmt] and TMTpro [@li2020tmtpro]) and iTRAQ [@ross2004itraq] multiplex several samples in one run, and each sample's tag releases its own reporter ion when the peptide fragments. spxtacular extracts these reporter intensities across spectra and can correct them for reagent isotope impurities by non-negative least squares. It assigns each impurity by its exact mass shift rather than a nominal 1 Da step, which keeps ^13^C and ^15^N impurities in the correct channel of each TMT and TMTpro N/C pair [@mcalister2012tmt].

## Readers

A single reader interface opens Bruker timsTOF `.d` directories, mzML [@martens2011mzml] files, Thermo `.raw` files and MGF, MS2 [@mcdonald2004ms2] or MSP peak lists. It selects the parser automatically from the file suffix. Every parser returns a `Spectrum` with acquisition metadata attached. Users can fetch spectra by scan number or native identifier, so search-engine results link directly back to their spectra. spxtacular parses MGF, MS2 and MSP itself. Optional companion packages handle mzML and Bruker data: `mzmlpy` [@mzmlpy] reads mzML files and `tdfpy` [@tdfpy] decodes `.d` directories without Bruker's native library. For Thermo `.raw` files, `fisher-py` [@fisherpy] wraps Thermo's .NET `RawFileReader`.

## Interoperability

Community standards and direct converters connect spxtacular to the wider mass spectrometry ecosystem. To annotate peptide spectra, `peptacular` [@peptacular] reads peptides written in ProForma [@leduc2022proforma] and generates their fragment ions, and `paftacular` [@paftacular] labels each matched peak in mzPAF [@klein2024mzpaf]. Spectral libraries in mzSpecLib 1.0 [@klein2024mzpaf] use the same labels, so spxtacular can save annotated spectra to a library and load them back. Beyond local files, public spectra load directly from PRIDE, MassIVE, PeptideAtlas and jPOST by Universal Spectrum Identifier [@deutsch2021usi], and the optional `spectrl` package [@spectrl] encodes and decodes spectra as a URL-safe token for sharing.

Optional converters move spectra between spxtacular, `matchms` [@huber2020matchms] and `spectrum_utils` [@bittremieux2023spectrumutils]. Conversion to `matchms` stores per-peak charge, isotope score and ion mobility in its metadata, so these fields survive a round trip even after `matchms` filters remove peaks. `spectrum_utils` has a narrower spectrum model, so that conversion warns about any field it drops. Users can therefore adopt spxtacular for any of its stages, such as deconvolution or scoring, within an existing `matchms` or `spectrum_utils` pipeline.

# Research impact statement

An ongoing study of transthyretin amyloidosis uses spxtacular to analyze lysine accessibility, which the study measures by labeling exposed lysines on the folded protein with isotopically distinct tags [@son2023cpp]. Peptides with two lysines yield positional isomers that co-elute and share one fragment spectrum, and spxtacular estimates the proportion of each. spxtacular also powers the processing and plotting in the public [`Spectra`](https://spectra.tacular.dev/) web viewer. spxtacular can turn a spectrum into a link that the viewer decodes in the browser, so users can share or cite a spectrum without attaching a file. No other publication describes spxtacular.

# AI usage disclosure

The authors used Anthropic Claude Sonnet 5.5 and Claude Opus 5.5 through Claude Code, OpenAI GPT-6.2 Astra through ChatGPT and Codex, and Google Gemini 4 Neon through Antigravity. These tools assisted with code implementation, refactoring, test scaffolding, documentation, and manuscript drafting and editing. The human authors made all architectural and design decisions, and reviewed, modified and validated all AI-generated code and text through manual inspection and the automated test suite. The authors take full responsibility for the software and the publication.

# Author contributions

Patrick T. Garrett designed and implemented the library and drafted the manuscript. John R. Yates III directed the project and revised the manuscript.

# Conflicts of interest

The authors declare no competing financial interests.

# Acknowledgements

We thank Claire Delahunty, Ph.D., for a careful reading of the manuscript. This work was supported by the U.S. National Institutes of Health (grants R01 HL165168, R01 AG077046, R01 MH100175 and R01 AG075862 to J.R.Y.) and by the Skaggs Graduate School of Chemical and Biological Sciences at The Scripps Research Institute (P.T.G.). The funders had no role in the design, implementation or description of the software.

# References
