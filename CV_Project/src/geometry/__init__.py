"""3D camera calibration, projection, and ground-plane geometry helpers."""

from src.geometry.calibration import (
    UNDISTORT_CRITERIA,
    CameraCalibration,
    SlantedPlane,
    backproject_pixel_to_ground,
    backproject_pixel_to_plane,
    compute_foot_vertical_jacobian,
    evaluate_scout_geometry,
    load_calibration,
    project_world_to_image,
    skew_ray_closest_distance,
    undistort_pixel_rays_world,
)

__all__ = [
    "UNDISTORT_CRITERIA",
    "CameraCalibration",
    "SlantedPlane",
    "backproject_pixel_to_ground",
    "backproject_pixel_to_plane",
    "compute_foot_vertical_jacobian",
    "evaluate_scout_geometry",
    "load_calibration",
    "project_world_to_image",
    "skew_ray_closest_distance",
    "undistort_pixel_rays_world",
]
