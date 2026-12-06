These 16 YAML files are unchanged SMERF image-collection definitions from
[MP-SfM](https://github.com/cvg/mpsfm/tree/fa49640862391437865b2fd89ca3db3e6948b63b/local/testsets/smerf),
commit `fa49640862391437865b2fd89ca3db3e6948b63b`, distributed under the accompanying
Apache-2.0 `LICENSE`. `provenance.json` records a SHA-256 digest of each file.

The scenes are Alameda, Berlin, London, and NYC. Each `minimal.yaml` defines 10
independent collections, while `low.yaml`, `medium.yaml`, and `high.yaml` define
5 collections each. The integer list elements are original COLMAP image IDs,
not image-array offsets or indices into sorted filenames.

The same ZipNeRF-undistorted archives are used by MP-SfM's SMERF preparation code.
Their overlap buckets describe sampled image collections, not pair-overlap bins
inside a full-scene reconstruction. See Table 2 and Appendix F.1 of
[MP-SfM: Monocular Surface Priors for Robust Structure-from-Motion](https://arxiv.org/html/2504.20040v1).
