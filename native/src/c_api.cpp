#include "blindspot/c_api.h"
#include "blindspot/core.hpp"

#include <algorithm>
#include <cstdio>
#include <exception>
#include <stdexcept>

namespace {
void set_error(char* error, size_t capacity, const char* message) noexcept {
  if (error && capacity) std::snprintf(error, capacity, "%s", message);
}
blindspot::Config convert_config(const bs_config& raw) {
  blindspot::Config result;
  result.vehicle_length_m = raw.vehicle_length_m; result.vehicle_width_m = raw.vehicle_width_m;
  result.max_ego_age_s = raw.max_ego_age_s; result.track_timeout_s = raw.track_timeout_s;
  result.association_gate_m = raw.association_gate_m; result.velocity_alpha = raw.velocity_alpha;
  result.min_confidence = raw.min_confidence; result.horizon_s = raw.horizon_s;
  result.critical_s = raw.critical_s; result.warning_s = raw.warning_s; result.caution_s = raw.caution_s;
  result.pedestrian_margin_s = raw.pedestrian_margin_s; result.lidar_gate_m = raw.lidar_gate_m;
  result.lidar_weight = raw.lidar_weight; result.roi_x_min = raw.roi_x_min; result.roi_x_max = raw.roi_x_max;
  result.roi_y_min = raw.roi_y_min; result.roi_y_max = raw.roi_y_max;
  return result;
}
}  // namespace

int32_t bs_api_version() noexcept { return 1; }
const char* bs_config_layout() noexcept {
  return "vehicle_length_m,vehicle_width_m,max_ego_age_s,track_timeout_s,association_gate_m,"
         "velocity_alpha,min_confidence,horizon_s,critical_s,warning_s,caution_s,pedestrian_margin_s,"
         "lidar_gate_m,lidar_weight,roi_x_min,roi_x_max,roi_y_min,roi_y_max";
}
size_t bs_abi_size(int32_t struct_id) noexcept {
  switch (struct_id) {
    case 0: return sizeof(bs_config);
    case 1: return sizeof(bs_ego);
    case 2: return sizeof(bs_point);
    case 3: return sizeof(bs_detection);
    case 4: return sizeof(bs_object);
    case 5: return sizeof(bs_result);
    default: return 0;
  }
}
const char* bs_build_type() noexcept {
#ifdef NDEBUG
  return "Release";
#else
  return "Debug";
#endif
}
const char* bs_compiler() noexcept {
#if defined(__clang__)
  return "Clang " __clang_version__;
#elif defined(__GNUC__)
  return "GCC " __VERSION__;
#else
  return "C++17 compiler";
#endif
}
void* bs_create(const bs_config* config, int32_t algorithm, char* error, size_t capacity) noexcept {
  set_error(error, capacity, "");
  try {
    if (!config) throw std::invalid_argument("Missing configuration");
    return new blindspot::Pipeline(convert_config(*config), static_cast<blindspot::Algorithm>(algorithm));
  } catch (const std::exception& exception) {
    set_error(error, capacity, exception.what());
  } catch (...) { set_error(error, capacity, "Unknown C++ construction error"); }
  return nullptr;
}
void bs_destroy(void* handle) noexcept { delete static_cast<blindspot::Pipeline*>(handle); }

int32_t bs_process(void* handle, double timestamp, const bs_ego* ego,
    const bs_detection* detections, size_t count, const bs_point* lidar, size_t lidar_count,
    int32_t has_lidar_timestamp, double lidar_timestamp, bs_object* objects, size_t output_capacity,
    bs_result* result, char* error, size_t capacity) noexcept {
  set_error(error, capacity, "");
  if (result) *result = bs_result{};
  try {
    if (!handle || !ego || !result || (count && (!detections || !objects)) || (lidar_count && !lidar))
      throw std::invalid_argument("Missing native input/output buffer");
    if (output_capacity < count) throw std::invalid_argument("Insufficient native output capacity");
    if (has_lidar_timestamp != 0 && has_lidar_timestamp != 1)
      throw std::invalid_argument("Invalid LiDAR timestamp presence flag");
    std::vector<blindspot::Detection> input;
    input.reserve(count);
    for (size_t i = 0; i < count; ++i) {
      const auto& detection = detections[i];
      input.push_back({static_cast<blindspot::ObjectType>(detection.label), detection.confidence,
        {detection.bbox[0], detection.bbox[1], detection.bbox[2], detection.bbox[3]}, detection.x, detection.y});
    }
    std::vector<blindspot::Point> points;
    points.reserve(lidar_count);
    for (size_t i = 0; i < lidar_count; ++i) points.push_back({lidar[i].x, lidar[i].y});
    const auto output = static_cast<blindspot::Pipeline*>(handle)->process(timestamp, input,
      {ego->timestamp, ego->x, ego->y, ego->yaw, ego->speed}, points,
      has_lidar_timestamp ? std::optional<double>(lidar_timestamp) : std::nullopt);
    result->status = output.stale_ego ? 1 : 0;
    result->object_count = output.objects.size();
    for (size_t i = 0; i < output.objects.size(); ++i) {
      const auto& object = output.objects[i];
      auto& target = objects[i];
      target = bs_object{};
      target.track_id = object.track_id; target.label = static_cast<int32_t>(object.detection.label);
      target.confidence = object.detection.confidence;
      std::copy(object.detection.bbox.begin(), object.detection.bbox.end(), target.bbox);
      target.x = object.detection.x; target.y = object.detection.y;
      target.relative_vx = object.relative_vx.value_or(0); target.relative_vy = object.relative_vy.value_or(0);
      target.ttc_s = object.ttc_s.value_or(0); target.velocity_valid = object.relative_vx.has_value();
      target.ttc_valid = object.ttc_s.has_value(); target.severity = static_cast<int32_t>(object.severity);
      target.in_region = object.in_region; target.tracked = object.tracked; target.fused = object.fused;
    }
    return 0;
  } catch (const std::exception& exception) {
    set_error(error, capacity, exception.what());
  } catch (...) { set_error(error, capacity, "Unknown C++ processing error"); }
  return -1;
}
