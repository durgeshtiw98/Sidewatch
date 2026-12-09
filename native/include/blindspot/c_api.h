#ifndef BLINDSPOT_C_API_H
#define BLINDSPOT_C_API_H
#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32)
# if defined(BLINDSPOT_BUILDING_LIBRARY)
#  define BS_API __declspec(dllexport)
# else
#  define BS_API __declspec(dllimport)
# endif
#else
# define BS_API __attribute__((visibility("default")))
#endif
#ifdef __cplusplus
extern "C" {
#define BS_NOEXCEPT noexcept
#else
#define BS_NOEXCEPT
#endif

/* ABI v1: enum labels pedestrian=0, vehicle=1, other=2;
 * algorithms footprint=0, raw_footprint=1, radial=2. */
typedef struct {
  double vehicle_length_m, vehicle_width_m, max_ego_age_s, track_timeout_s, association_gate_m;
  double velocity_alpha, min_confidence, horizon_s, critical_s, warning_s, caution_s, pedestrian_margin_s;
  double lidar_gate_m, lidar_weight, roi_x_min, roi_x_max, roi_y_min, roi_y_max;
} bs_config;
typedef struct { double timestamp, x, y, yaw, speed; } bs_ego;
typedef struct { double x, y; } bs_point;
typedef struct { int32_t label; double confidence, bbox[4], x, y; } bs_detection;
typedef struct {
  uint64_t track_id;
  int32_t label;
  double confidence, bbox[4], x, y, relative_vx, relative_vy, ttc_s;
  int32_t velocity_valid, ttc_valid, severity, in_region, tracked, fused;
} bs_object;
typedef struct { int32_t status; size_t object_count; } bs_result;

BS_API int32_t bs_api_version(void) BS_NOEXCEPT;
/* Struct IDs: config=0, ego=1, point=2, detection=3, object=4, result=5. */
BS_API size_t bs_abi_size(int32_t struct_id) BS_NOEXCEPT;
BS_API const char* bs_build_type(void) BS_NOEXCEPT;
BS_API const char* bs_compiler(void) BS_NOEXCEPT;
BS_API const char* bs_config_layout(void) BS_NOEXCEPT;
BS_API void* bs_create(const bs_config* config, int32_t algorithm, char* error, size_t error_capacity) BS_NOEXCEPT;
BS_API void bs_destroy(void* handle) BS_NOEXCEPT;
/* Caller owns valid input/output arrays. Output capacity must be >= detection_count.
 * Returns 0 on success, -1 on error. No C++ exception crosses this interface.
 * One handle must not be used concurrently without external synchronization. */
BS_API int32_t bs_process(void* handle, double timestamp, const bs_ego* ego,
    const bs_detection* detections, size_t detection_count, const bs_point* lidar, size_t lidar_count,
    int32_t has_lidar_timestamp, double lidar_timestamp, bs_object* objects, size_t output_capacity,
    bs_result* result, char* error, size_t error_capacity) BS_NOEXCEPT;

#ifdef __cplusplus
}
#endif
#endif
