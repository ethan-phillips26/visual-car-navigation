"""Which drives are used for what. Fixed; do not move drives between lists.

DEV   tune freely.
VAL   accept or reject a change. Never sweep parameters on these. (The former "held-out" set:
      scored once with frozen settings on 2026-12-24, so no longer untouched.)
TEST  never looked at while developing. Score at milestones only, and write down every time.
KITTI other camera, other country, short drives. Secondary check.

comma2k19 entries: name -> (chunk, route, first segment, last segment).
"""
_C = "99c94dc769b5d96e|"   # Honda Civic
_R = "b0c9d2329ad1606b|"   # Toyota RAV4

DEV = {
    "d1_night_city": (3, _C + "2018-06-02--21-21-45", 4, 21),
    "d2_city": (7, _C + "2018-07-20--16-43-04", 0, 11),
    "d3_mixed": (5, _C + "2018-07-06--11-17-49", 4, 23),
    "d4_rav4": (1, _R + "2018-08-17--14-17-47", 5, 13),
    "d5_mixed": (10, _C + "2018-11-16--15-11-03", 0, 19),
}
VAL = {
    "h1_city": (9, _C + "2018-10-28--10-45-34", 6, 13),
    "h2_night": (8, _C + "2018-09-12--22-04-39", 10, 22),
    "h3_mixed": (6, _C + "2018-07-09--14-08-31", 12, 33),
    "h4_dusk": (8, _C + "2018-08-17--19-52-03", 4, 26),
    "h5_rav4": (1, _R + "2018-07-29--12-02-42", 27, 31),
    "h6_night": (9, _C + "2018-10-25--20-02-58", 25, 35),
    "h7_long": (8, _C + "2018-09-19--16-09-16", 7, 37),
}
# Chosen 2026-12-25 00:00 from route metadata only (night = start hour >= 19, highway = over 1.2 km/min),
# before any video of them was downloaded. Routes are not used in DEV or VAL.
TEST = {
    "t1_night_mixed": (9, _C + "2018-10-12--20-13-54", 5, 16),
    "t2_night_highway": (10, _C + "2018-11-12--23-26-14", 4, 16),
    "t3_day_highway": (6, _C + "2018-07-11--10-10-11", 3, 17),
    "t4_city": (7, _C + "2018-07-20--16-07-46", 7, 15),
    "t5_rav4_night": (2, _R + "2018-09-20--19-47-23", 4, 17),
    "t6_rav4_day": (2, _R + "2018-10-09--15-48-37", 11, 25),
    "t7_stop_and_go": (4, _C + "2018-06-09--19-18-40", 30, 43),
    "t8_evening_mixed": (5, _C + "2018-07-05--19-49-34", 7, 23),
}
KITTI = ["0027", "0034", "0018", "0033"]

# Boreas (Toronto): name -> sequence. Chosen 2026-12-25 from S3 metadata and a few sampled frames,
# before anything was evaluated. BOREAS may be tuned on; BOREAS_TEST is never scored during development.
# The night drives first picked (2021-09-08-21-00, 2021-11-06-18-55) have no released poses, so:
# dev night = 2021-09-14-20-00 (dry, clear lens), test night = 2024-12-23-17-18 (after dusk, wet snow
# on the lens). Most drives share the same suburban route (Glen Shields), so dev and test overlap on roads.
BOREAS = {
    "boreas_night": "2021-09-14-20-00",
    "boreas_rain": "2021-04-29-15-55",
    "boreas_skyway": "2024-12-04-12-08",
    "boreas_downtown": "2025-08-06-07-05",
}
BOREAS_TEST = {
    "boreas_t_freeway": "2025-08-13-11-52",
    "boreas_t_night": "2024-12-23-17-18",
    "boreas_t_snow": "2021-01-26-11-22",
}
# which flat-earth reference point each drive uses (eval/boreas.py AREAS)
BOREAS_AREA = {"boreas_night": "glenshields", "boreas_rain": "glenshields", "boreas_skyway": "skyway",
               "boreas_downtown": "downtown", "boreas_t_freeway": "freeway",
               "boreas_t_night": "glenshields", "boreas_t_snow": "glenshields"}
# PIE (Toronto, consumer dashcam, real OBD speed): name -> (set, consecutive 10-minute clips).
PIE = {"pie_s3": (3, [10, 11, 12])}          # downtown, stop and go
PIE_TEST = {"pie_t_s6": (6, [5, 6, 7])}      # never scored during development

# Camera height above the road, metres. Fitted on DEV drives (not measured), used when there is no speed.
HEIGHT = {"99c94dc769b5d96e": 1.165, "b0c9d2329ad1606b": 1.31, "kitti": 1.65,
          "boreas": 1.86,  # fitted on the BOREAS dev drives (roof-mounted camera)
          "pie": 1.27}     # stated by the dataset


def all_comma():
    return {**DEV, **VAL, **TEST}
