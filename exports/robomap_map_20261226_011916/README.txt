Download the map: one ZIP with pictures, a 3D model and the raw data.

Contents of robomap_map_<date>.zip
  map_2d.png        top view: free / obstacle seen / obstacle guessed / unknown
                    (+ hazards, exits and escape route in rescue mode)
  map_3d.png        the isometric 3D view, large
  map_3d.obj/.mtl   3D model of the occupied voxels (metres), opens in Blender,
                    Windows 3D Viewer, MeshLab, online OBJ viewers...
  map_data.npz      numpy arrays: ai_prob (rows x cols), occupied3d (layers x rows x cols), seen
  map_info.json     sizes, units, legend, scene summary
