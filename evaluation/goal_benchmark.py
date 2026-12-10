from __future__ import annotations
import numpy as np
from datasets.route_builder import OccupancyRouteSetBuilder,RouteSpec
from .shortest_path import astar,inflate,nearest_free,sparse_grid

ROBOT_RADIUS={"anymal":0.35,"diff":0.50}

def build_from_record(record):
    sparse=np.load(record["route_set"]["map_reference"],allow_pickle=False);goal=np.asarray(record["fixed_goal"]["xy_local"],float)
    return OccupancyRouteSetBuilder(RouteSpec(max_candidates=6,points_per_candidate=80)).build(sparse,goal),sparse,goal

def prepare_episode(record,robot,base=None):
    route,sparse,goal=base if base is not None else build_from_record(record)
    blocked=inflate(sparse_grid(sparse),ROBOT_RADIUS[robot]/0.5);start=np.asarray(route["grid_start"])
    goal_cell=np.rint(goal/0.5+start).astype(int);s=nearest_free(blocked,start);g=nearest_free(blocked,goal_cell)
    cells,shortest=(None,float("inf")) if s is None or g is None else astar(blocked,s,g,0.5)
    return route,blocked,start,goal,cells,shortest,s,bool(blocked[tuple(start)])
