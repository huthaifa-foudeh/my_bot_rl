# Native maps: box-wall mazes and real places

Branch `native-maps`. The team's voice notes: the Perlin maps are noisy and glitchy, the robot gets inside walls,
and they want real places (not huge, indoor and outdoor). This branch adds two new map sources next to Perlin:

* **box mazes**: the same maze graph, phases and episode meta as the Perlin maze, but every wall is a Gazebo
  `<box>` on a flat floor;
* **real places**: 20-25 m crops of real buildings (from occupancy-grid images, e.g. SLAM maps) and real
  outdoor areas (from OpenStreetMap), converted to boxes and cylinders.

Perlin stays the default, so nothing changes until you switch.

## 1. How to switch

The env picks the generator at every reset from an environment variable (set it before launching anything that
creates `GazeboPerlinNavEnv`: training workers, eval, `run_episode.py`):

```bash
export MY_BOT_RL_MAP_SOURCE=boxmaze      # perlin (default) | boxmaze | real | mix
export MY_BOT_RL_MAP_MIX="boxmaze:0.6,real:0.4"            # weights for mix (perlin may be added)
export MY_BOT_RL_REAL_MAPS=willow_garage_a,hampton_court_maze   # optional: only these real maps
export MY_BOT_RL_REAL_MAPS_DIR=/path/to/other/maps             # optional: another folder of map JSONs
```

`ros2 launch` passes the variable on to every node it starts, and `launch_parallel_training.sh` starts its
workers from the same shell, so `export` then launch as usual. After pulling, rebuild once:
`colcon build --packages-select my_bot_rl` (the real maps are installed with the package).

## 2. What changed

| file | what |
|---|---|
| `my_bot_rl/terrain/boxworld.py` | new: box/cylinder primitives, occupancy grids, robot-clearance free space (0.24 m, same as Perlin; 0.32 m for roadmap nodes), roadmap, geodesic grid, SDF writer (wall friction 0.35), previews |
| `my_bot_rl/terrain/box_maze.py` | new: box-wall maze generator (`generate_box_maze_episode`, same signature and meta as Perlin) |
| `my_bot_rl/terrain/real_places.py` | new: loads `maps/real/*.json`, picks start/goal on the map's roadmap with the maze phase rules |
| `my_bot_rl/terrain/map_source.py` | new: `generate_terrain_episode` dispatcher (env vars above) |
| `my_bot_rl/env/nav_env.py` | uses `generate_terrain_episode` (reset + prefetch); the episode log line names the map and its boxes/triangles; three reset fixes (below) |
| `maps/real/` | 5 real maps (JSON + preview PNG + README with sources and licences); installed by `CMakeLists.txt` |
| `tools/native_maps/convert_osm.py` | OpenStreetMap -> map (outdoor) |
| `tools/native_maps/convert_occupancy.py` | occupancy-grid image / map_server YAML -> map (indoor) |
| `tools/native_maps/test_maps.py` | offline checks of every generator and map |
| `tools/native_maps/wall_test.py` | headless Gazebo crash test into walls (box maps and Perlin) |
| `tools/native_maps/sim_only.launch.py`, `run_episode.py` | Gazebo + bridge without the collector; short episodes with a checkpoint |
| `docs/native_maps/` | previews, wall-test and episode results |

### Box mazes (`box_maze.py`)

* Phases 3-8: the Perlin maze graph itself (`perlin._generate_rat_maze_graph` on the 6x6 node grid of the 14 x 14 m
  arena), `PHASE_MAZE_CFG` (corridor half widths 0.54 -> 0.44 m, dead-end punching), the same
  `_pick_maze_start_goal_yaw`, `phase_max_steps` and perimeter walls. Corridors are carved on a 0.1 m grid
  (width 2*half_w + 0.05..0.35 m, junction/dead-end/start/goal chambers 1.3-1.7 m), node rows/columns are
  jittered by up to 0.18 m so mazes do not look identical, and the solid cells are merged into 80-120 boxes
  (1.0 m high). Generation takes ~9 ms (Perlin: 0.9-1.3 s).
* Phases 1-2: the 20 x 12 m runway with the 4 `V1_START_POSITIONS` and the goal at (0, 0): two curved lanes per
  start, one central block between them and loose rotated blocks (0.4-1.4 m), all 4 starts verified to reach
  the goal. ~33 ms.
* Meta: every key the env reads (`start_*`, `goal_*`, `graph_path_m`, `geo_xs/geo_ys/geo_dist_grid`,
  `nodes_xy/adj_idx`, `shortest_path_idx`, `has_dead_end`, ...) plus `map_source`, `map_kind`, `num_boxes`,
  `occupancy`, `prims`.
* **Floor: flat** (the world's ground plane). The heightmap option was not built: Perlin's floor bumps were part of
  the "glitchy" problem and the robot is a flat-floor indoor/outdoor car; low bumps can be added later as thin
  boxes if wanted.
* **Wall friction 0.35** on every box/cylinder (`boxworld.WALL_MU`): the wheels have mu 1.4, and against
  default-friction (1.0) walls a head-on crash at full speed let the front wheel climb the wall and flip the
  robot (seen in the first wall test, below). The floor is unchanged (1.0).

### Real places (`maps/real/`)

| map | kind | size | walls | from |
|---|---|---|---|---|
| `hampton_court_maze` | outdoor | 25 m | 58 boxes (hedges, 0.7 m x 2 m) | OSM: Hampton Court Palace hedge maze, London |
| `muharraq_alleys` | outdoor | 25 m | 27 boxes (building outlines) | OSM: Muharraq old town alleys, Bahrain |
| `college_courtyard` | outdoor | 25 m | 40 boxes (buildings, walls) | OSM: Trinity College courts, Cambridge |
| `willow_garage_a` | indoor | 20 m | 858 boxes (walls + furniture seen by the laser) | Willow Garage office laser map (stage_ros, BSD) |
| `willow_garage_b` | indoor | 20 m | 895 boxes | same building, another crop |

Every map file holds the primitives, the 0.1 m occupancy grid, a roadmap (nodes every ~1.5 m on robot-reachable
floor, linked when the straight segment is clear) and a far start/goal check. Each episode picks a map, then a
start and goal on the roadmap with the maze phase rules (`_pick_maze_start_goal_yaw`, phases 1-2 behave like 3),
and computes the geodesic grid to the goal. Previews: `maps/real/<name>.png`.

Roadmap nodes are the only possible starts and goals, so they get more room than the paths between them: at
least 0.32 m from any wall on the grid (`boxworld.NODE_CLEARANCE_M`), against 0.24 m for the robot-width free
space the paths and the geodesic reward use. The robot's footprint (0.39 x 0.34 m) reaches 0.26 m from its centre
at the corners, so with 0.24 m a robot that starts turned the wrong way can start touching a wall; the exact check
in `test_maps.py` (4.1) now proves every node clear at every yaw.

**Licences.** OSM data (c) OpenStreetMap contributors, ODbL 1.0: the three OSM maps are derived databases; keep
the attribution (stored in each JSON and printed on each preview) and share changed versions under ODbL. The
Willow Garage map comes from `ros-simulation/stage_ros` (BSD).

**Al-Balad (Jeddah) and the KAUST campus were tried first and dropped:** OpenStreetMap has very few building
outlines there (about 124 in the 0.5 km2 Al-Balad core; the densest 25 m window is one large building, and KAUST's
academic core gave one building edge and a tree row). Their presets are kept in `convert_osm.py`
(`al_balad_alleys`, `campus_courtyard`) and their previews in `docs/native_maps/rejected/`. Muharraq (another
Gulf historic alley district, well mapped) and a Cambridge college court took their places. If someone maps the
Al-Balad alleys in OSM (or traces them), re-run `convert_osm.py --preset al_balad_alleys`.

**OSM building outlines:** a building that is not a plain rectangle becomes a ring of 0.30 m wall boxes centred on
its outline, so the walls stick out 0.15 m beyond the polygon. The converter first put only the polygon into the
occupancy grid; it now rasterises the ring boxes too, so starts, goals and the geodesic reward see the real walls.

### Episode reset fixes (`nav_env.py`, every map source, Perlin included)

The short Gazebo episodes (4.3) showed three bugs in `GazeboPerlinNavEnv.reset()`; they are not specific to the
new maps:

1. **Stale course after a restart.** The old course was removed only from the second episode of a process on
   (`episode_id > 0`). A process that starts against a Gazebo that is already running (a restarted collector, a
   test script) left the previous course in place, gz refused to create the new `course_obstacles` (the name
   exists), and the robot drove in the old walls while the reward used the new map. Reset now always removes the
   course first (a missing model only logs "not found" in gz).
2. **Robot inside the new walls.** The new course was created while the robot still stood where the last episode
   ended, which can be inside a wall of the new map, and it was teleported only afterwards: for a moment the
   physics had a robot inside a wall, which it resolves with a push. Not seen to cause a failure on its own, but
   free to avoid: the robot is now teleported to the new start before the new course exists.
3. **First step rewarded from the previous episode's pose.** `/sim/robot_pose` can lag the teleport (the executor
   handles one callback per `spin_once` and `/clock` floods it), so `prev_goal_dist`, `prev_geo_dist` and
   `prev_cos_tilt` could be taken at the old pose (seen in the first episode of a run: 42.5 m to the goal instead
   of 3.2 m). That gives the first transition of the episode a large, wrong `r_goal`/`r_tilt` (bounded by the
   Gaussian profiles, but a bad transition in the replay buffer). How often this hit the Perlin training runs is
   not known. Reset now waits (up to 3 s) until the pose is at the new start, and logs a warning if it never
   gets there.

## 3. Making more maps

Outdoor, from OpenStreetMap (Overpass API; raw data cached in `~/.cache/my_bot_rl/osm/`):

```bash
python3 tools/native_maps/convert_osm.py --preset hampton_court_maze
python3 tools/native_maps/convert_osm.py --name our_campus --title "..." --lat 24.7136 --lon 46.6753 --size 20 [--rotate 15]
```

buildings -> boxes (rectangles) or rings of 0.3 m wall boxes; walls/fences/hedges -> thin boxes along each
segment; trees -> cylinders; water, fountains, scrub -> solid; bollards/planters -> small blocks. Paths, grass and
squares are floor.

Indoor, from an occupancy grid (any ROS map: `ros2 run nav2_map_server map_saver_cli -f lab` after driving the
real robot with slam_toolbox gives exactly this input):

```bash
python3 tools/native_maps/convert_occupancy.py --yaml ~/maps/lab.yaml --name our_lab --auto 2      # best 2 crops
python3 tools/native_maps/convert_occupancy.py --yaml ~/maps/lab.yaml --name our_lab_hall --center 12 8 --size 20
```

Unknown (grey) pixels and the crop edges become walls, gaps under 0.4 m between walls are closed (the robot needs
0.48 m), scan specks are dropped, and wall cells are merged into boxes 2.0 m high. The Willow Garage preset expects
the image in `~/native_maps_data/stage_ros_willow/willow-full.pgm`:

```bash
mkdir -p ~/native_maps_data/stage_ros_willow && cd ~/native_maps_data/stage_ros_willow
curl -fLO https://raw.githubusercontent.com/ros-simulation/stage_ros/lunar-devel/world/willow-full.pgm
```

Then `python3 tools/native_maps/test_maps.py` checks every map (reachable start/goal on the inflated grid, exact
footprint clearance at every roadmap node, SDF has only boxes/cylinders, meta keys match Perlin).

## 4. Test results

All on Saad (WSL2 Ubuntu 24.04, ROS 2 Jazzy, Gazebo Harmonic 8, DART), 2026-12-07. Logs:
`~/saad_setup_logs/06_native_maps.log`, `07_wall_test.log`, `08_episode.log`.

### 4.1 Offline checks (`tools/native_maps/test_maps.py`): all passed

* 96 box mazes (12 seeds x phases 1-8) and 60 real-place episodes (12 x 5 maps): meta has every Perlin key,
  finite geodesic grid, start and goal on robot-reachable floor with 0.24 m clearance, the geodesic route from
  start ends at the goal, `graph_path_m` >= straight distance, SDF = one static `course_obstacles` model with
  only boxes/cylinders (no mesh) and one collision per primitive.
* Exact footprint check (no grid): the robot's 0.39 x 0.34 m footprint, turned to each of 16 yaws, against every
  primitive and the perimeter walls, must keep >= 2 cm. Checked at the start and goal of all 96 mazes and at
  every roadmap node of the real maps (675 nodes = every possible start and goal). Smallest gaps:

  | maps | smallest gap |
  |---|---|
  | box mazes, phases 1-2 / 3-8 | 100 cm / 52 cm |
  | `hampton_court_maze` (76 nodes), `college_courtyard` (189) | 9.2 cm |
  | `muharraq_alleys` (178) | 7.3 cm |
  | `willow_garage_b` (118) / `willow_garage_a` (114) | 4.2 cm / 3.0 cm |

  Before the node-clearance and building-outline fixes (section 2), 10-62 nodes per real map failed it: a robot
  starting there touched a wall or overlapped it by up to 10 cm.
* Box mazes: 51-120 boxes; 9 ms per maze (phases 3-8), 33 ms (phases 1-2). Perlin: 0.9-1.3 s and
  134k-225k triangles per map. Real-place episodes: 7-25 ms.

### 4.2 Wall crash test in Gazebo (`tools/native_maps/wall_test.py`)

The training robot (xacro, AckermannSteering, same world physics: DART, 4 ms steps) is placed 1.1-1.8 m in front
of a wall with a clear lane, driven straight at **0.48 m/s** (the policy's top speed) and at **1.2 m/s** (the
plugin's maximum), and kept pushing for 2 s after contact. 5 walls per map x 2 speeds. PASS = touched the wall,
footprint penetration < 3 cm, centre never inside a wall, not through, base never > 0.20 m above the floor.
Results: `docs/native_maps/wall_test.json` and `.png`.

| map | geometry | passed | max penetration | max rise | max tilt | physics RTF* |
|---|---|---|---|---|---|---|
| box maze, phase 8 | 118 boxes | **10/10** | 0.4 cm | 1.7 cm | 7.2 deg | 6.5 |
| real: willow_garage_a (indoor) | 858 boxes | **10/10** | 2.7 cm** | 1.7 cm | 7.2 deg | 3.0 |
| real: hampton_court_maze (outdoor, rotated hedges) | 58 boxes | **10/10** | 0.4 cm | 1.1 cm | 4.4 deg | 6.8 |
| Perlin, phase 8 (old maps) | 139,080 triangles | **0/10** | 11-32 cm*** | 31 cm | 180 deg | 7.6 |

("max rise" = how far the base rose above its resting height; a trial fails when the base gets more than 0.20 m
above the floor.) On the Perlin mesh the robot climbed its walls in 6 of 10 crashes, turned upside down in 4 (one
of them at 0.48 m/s) and tilted past the env's 46 deg rollover limit in 2 more, had its centre inside the wall in
4, and every crash put part of the footprint 11 cm or more into the wall: this is the "robot gets inside walls"
the team saw. On box walls nothing of the kind happened at either speed. (Final run, after all the fixes below;
an earlier run with the same walls gave the same pass counts.)

\* sim seconds per wall second with physics only (no Sensors system); in training, rendering the lidar and depth
camera costs more. The Willow maps have many small boxes (furniture), which halves physics speed here.
\** the footprint used for the measurement is the robot's bounding rectangle (0.39 x 0.34 m); the real shape is a
rounded chassis plus four wheels, so an obstacle between the front wheels sits ~2.5 cm inside the rectangle
while only touching the chassis nose. Flat walls: <= 0.44 cm.
\*** estimated on Perlin's 0.12 m grid (any solid between 3.5 and 38 cm above the floor), +/- 6 cm.

**First run, before the wall-friction fix** (walls at the SDF default mu 1.0, `wall_test_mu1.json/png`): box
maze 10/10, but Willow 7/10 and Hampton 8/10 - the robot flipped over in 5 crashes, because the front wheels
(mu 1.4) gripped the wall and climbed it. With `WALL_MU = 0.35` on all native walls: 30/30.

### 4.3 Short end-to-end episodes (`tools/native_maps/run_episode.py`)

Gazebo with sensors and the ROS bridge (`sim_only.launch.py`: the training world and robot, headless, no
collector), the training env `GazeboPerlinNavEnv` and the actor from `phase7_passed_50pct.pt` (trained on Perlin
only, not fine-tuned) on the GPU; phase 7, at most 80 steps (24 s of sim time) per episode. Results:
`docs/native_maps/episode_*.json`; log: `08_episode.log`.

| map | straight / path to the goal | after <= 80 steps | closest | min LiDAR | max tilt | RTF |
|---|---|---|---|---|---|---|
| box maze, seed 11 | 3.2 m / 13.9 m | not reached: the goal is behind a wall, the robot went back and forth near the start | 2.7 m | 0.40 m | 0.0 deg | 5.9 |
| box maze, seed 12 | 6.5 m / 13.8 m | not reached: followed the corridors, 1.0 m short at step 80 | 1.0 m | 0.16 m | 0.3 deg | 5.8 |
| real: `willow_garage_a` | 4.4 m / 6.9 m | not reached: came within 1.1 m, then drove away | 1.1 m | 0.17 m | 0.1 deg | 2.6 |
| real: `muharraq_alleys` | 4.8 m / 5.2 m | **goal reached** in 36 steps | 0.6 m | 0.40 m | 0.0 deg | 6.3 |
| Perlin, seed 21 (old maps) | 11.4 m / 23.0 m | not reached: stuck on the mesh after 10 steps | 10.4 m | 0.45 m | 21 deg | 2.5 |

* Every map source runs end to end through the training env: reset (course removed, robot moved to the start,
  new course created, geodesic grid), sensors, actor, reward and done flags. Reset takes 1.4-1.6 s on the native
  maps and 2.7 s on Perlin.
* This is not an evaluation: one episode per map, 80 steps against `max_steps` of 360-600, and a policy that has
  never seen box walls. It shows that the pipeline works; success rates come from the fine-tuning and the
  hold-out evaluation in section 5.
* Speed with sensors rendering (RTF, sim seconds per wall second): 5.8-6.3 on the box maze and the outdoor map,
  but only 2.6 on Willow (858 boxes, as slow as Perlin's 2.5). See section 5, item 5.
* The first run of this test found the reset bugs of section 2: the Willow, Muharraq and Perlin episodes ran in the
  box maze left over from the previous process, and the Muharraq start was on that maze's outer wall, so the robot
  rolled over at step 5. The table above is the run after the fixes: the gz log shows one "course_obstacles not
  found" (the very first reset, on a fresh Gazebo) and every later process removed the previous course.

## 5. Training plan (not run here)

Fine-tune the current policy instead of starting over: `phase7_passed_50pct.pt` holds the full TD3 state
(actor, critic, targets, optimizers, 124,434 updates), and `train.py` resumes from `<ckpt-dir>/best_actor.pt`
without warm-up or behaviour cloning.

```bash
source environment/activate_rl.sh
mkdir -p ~/rl_ckpt_native
cp ros2_ws/src/my_bot_rl/checkpoints/phase7_passed_50pct.pt ~/rl_ckpt_native/best_actor.pt
export MY_BOT_RL_CKPT_DIR=~/rl_ckpt_native                  # new folder: the old Perlin run stays untouched
export MY_BOT_RL_MAP_SOURCE=mix
export MY_BOT_RL_MAP_MIX="boxmaze:0.7,real:0.3"             # stage A
export MY_BOT_RL_REAL_MAPS=hampton_court_maze,muharraq_alleys,willow_garage_a   # training maps
ros2_ws/src/my_bot_rl/scripts/launch_parallel_training.sh 0 0 3000 6.0 2 false
```

1. **Stage A (~3k TD3 episodes): 70 % box mazes, 30 % real places.** The box mazes keep the curriculum phases
   meaningful (same graph, same promotion rules), so the policy re-learns walls that do not give way. With no
   `training_report.json` in the new folder the curriculum starts at phase 1; the policy should pass the early
   phases quickly (to start higher, copy the old report and edit `curriculum_phase`).
2. **Stage B: 50/50** once phases 6-8 are passed at >= 50 % on box mazes; add new real maps here (the team's own
   lab from a SLAM map is the most useful one: `convert_occupancy.py --yaml lab.yaml --auto 3`).
3. **Hold-out evaluation:** keep `college_courtyard` and `willow_garage_b` out of training and test on them with
   `run_episode.py --source real --map college_courtyard --episodes 20` (and box mazes at phase 8), against the
   Perlin-trained checkpoint. Success on unseen real places is the number that matters.
4. **No Perlin** in the mix: its walls let the robot climb in, and a policy can learn to rely on that. If rough
   floors are wanted, add them as low boxes in the native maps rather than going back to the mesh.
5. Watch: collisions and stuck timeouts in the Willow maps (furniture clutter, narrow doors), episode length on
   the 25 m maps (`phase_max_steps` grows with the path length), and the simulation speed with many boxes: with
   sensors, Willow runs at RTF 2.6 against ~6 for the box mazes (4.3). If that limits training throughput, keep
   Willow's share small, or try a coarser cleanup (`convert_occupancy.py --preset willow_garage --min-blob 20`
   drops more furniture specks, so fewer boxes; not tried: check the previews and re-run `test_maps.py`).
