# Real-place maps (`MY_BOT_RL_MAP_SOURCE=real`)

Each `<name>.json` is one 20-25 m crop of a real place, converted to Gazebo boxes/cylinders + an occupancy grid +
a roadmap (see `my_bot_rl/terrain/real_places.py`). `<name>.png` is its preview: grey boxes = walls, light grey =
floor the robot's centre cannot reach (closer than 0.24 m to a wall), blue = roadmap (its nodes are the possible
starts and goals and keep >= 0.32 m from walls), line = a far start/goal check.

| map | kind | source | licence / attribution |
|---|---|---|---|
| `hampton_court_maze` | outdoor | OpenStreetMap, Hampton Court Palace hedge maze (London) | ODbL 1.0, "Map data (c) OpenStreetMap contributors" |
| `muharraq_alleys` | outdoor | OpenStreetMap, Muharraq old town (Bahrain) | ODbL 1.0, "Map data (c) OpenStreetMap contributors" |
| `college_courtyard` | outdoor | OpenStreetMap, Trinity College courts (Cambridge) | ODbL 1.0, "Map data (c) OpenStreetMap contributors" |
| `willow_garage_a`, `willow_garage_b` | indoor | Willow Garage office laser map, `willow-full.pgm` from ros-simulation/stage_ros | BSD (stage_ros) |

The OpenStreetMap-derived maps are derived databases under the Open Database License: keep the attribution
(it is also stored in every JSON and printed on every preview) and share changed versions under ODbL.
<https://www.openstreetmap.org/copyright>

Regenerate / add maps:

```bash
source environment/activate_rl.sh
python3 tools/native_maps/convert_osm.py --preset hampton_court_maze        # or --name/--lat/--lon/--size
python3 tools/native_maps/convert_occupancy.py --preset willow_garage       # or --yaml <map_saver yaml> --auto 2
python3 tools/native_maps/test_maps.py                                      # checks every map here
```

Restrict training to some maps with `MY_BOT_RL_REAL_MAPS=name1,name2`, or point `MY_BOT_RL_REAL_MAPS_DIR` at
another folder. Details: `docs/NATIVE_MAPS.md`.
