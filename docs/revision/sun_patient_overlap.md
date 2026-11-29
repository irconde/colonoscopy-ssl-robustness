# Patient overlap between SUN cases

## Evidence

Every SUN frame keeps its original file name in `source_frame_id` (SUN metadata,
`manifests/frames.parquet`), of the form

`case_M_<YYYYMMDDhhmmss>_<recording id>_<a>_<b>_<c>-<d>_<annotation tag>_ayy_image<NNNN>.jpg`

e.g. `case_M_20181015101337_0U62363101576536_1_005_001-1_a14_ayy_image0001.jpg`. The pair
(timestamp, recording id) is constant within each of the 113 cases (100 positive, 13 negative
videos), and timestamp and id always occur together: 82 distinct timestamps, 82 distinct ids, 82
distinct pairs. A pair identifies one colonoscopy recording, hence one patient. Cases sharing a
recording differ in polyp location, size and morphology (e.g. SUN_0005/0006/0007: transverse,
sigmoid and descending colon), i.e. they are different polyps of the same procedure.

- 100 positive cases come from **72 recordings**; 18 recordings contain 2-6 polyps.
- 13 negative videos come from 12 recordings; NEG_SUN_case1 and NEG_SUN_case3 share a recording.
- 3 negative videos share the recording of a positive case: NEG_SUN_case1 and NEG_SUN_case3
  (SUN_0045), NEG_SUN_case10 (SUN_0048).
- Recordings of different days cannot be linked (each id occurs with one timestamp only), so two
  recordings of the same patient on different dates, if any, cannot be detected; the number of
  patients is at most 82.

The premise "100 cases from 99 patients with one shared pair" does not match the metadata: at most
72 patients contribute positive cases.

Recordings with more than one case:

| Recording (datetime_id) | Cases |
|---|---|
| 20181017100226_0U62367101735926 | SUN_0022, SUN_0023, SUN_0024, SUN_0025, SUN_0026, SUN_0031 |
| 20181018093806_0U62363101890605 | SUN_0027, SUN_0028, SUN_0029, SUN_0030 |
| 20190109095638_0U62372010945338 | SUN_0076, SUN_0080, SUN_0081 |
| 20181211093229_0U62367121175028 | SUN_0012, SUN_0061, SUN_0062 |
| 20181109094641_0U62372110931241 | NEG_SUN_case1, NEG_SUN_case3, SUN_0045 |
| 20190121095240_0U62368012118740 | SUN_0091, SUN_0092, SUN_0093 |
| 20181015101337_0U62363101576536 | SUN_0005, SUN_0006, SUN_0007 |
| 20181109101724_0U62368110954624 | NEG_SUN_case10, SUN_0048 |
| 20181207092523_0U62372120765622 | SUN_0059, SUN_0060 |
| 20181022094701_0U62368102271800 | SUN_0033, SUN_0034 |
| 20181120115731_0U62368112064030 | SUN_0011, SUN_0052 |
| 20181025095048_0U62372102595347 | SUN_0035, SUN_0036 |
| 20181029094800_0U62368102981259 | SUN_0039, SUN_0040 |
| 20181213092448_0U62363121315648 | SUN_0064, SUN_0065 |
| 20181214095357_0U62368121473456 | SUN_0068, SUN_0069 |
| 20190117105747_0U62368011712547 | SUN_0089, SUN_0090 |
| 20190110094509_0U62363011095308 | SUN_0077, SUN_0078 |
| 20181213131150_0U62365121395349 | SUN_0066, SUN_0067 |
| 20190116094421_0U62363011675020 | SUN_0086, SUN_0087 |
| 20190111094523_0U62372011160922 | SUN_0082, SUN_0083 |

## Consequence for the submitted split

The submitted `sun_full` pack splits by case. Cases of the same recording fall in different
splits:

| Splits | Shared recordings (cases) |
|---|---|
| train / val | SUN_0090 / SUN_0089; SUN_0023, 0024, 0025, 0031 / SUN_0026; SUN_0092, 0093 / SUN_0091 |
| train / test | SUN_0023, 0024, 0025, 0031 / SUN_0022; SUN_0011 / SUN_0052; SUN_0027, 0029, 0030 / SUN_0028 |
| val / test | SUN_0026 / SUN_0022 |

Three of the 15 positive test cases (SUN_0022, SUN_0028, SUN_0052) share their patient (recording)
with training cases. The negative videos do not cross splits.

## Consequence for the revision

Cross-validation folds are built by recording: all cases of a recording, positive and negative,
go to the same fold, and the bootstrap cluster for test-sampling variance is the recording.
