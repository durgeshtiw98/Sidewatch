#pragma once

#include <array>
#include <cstdint>
#include <map>
#include <optional>
#include <vector>

namespace blindspot {

enum class ObjectType : int { Pedestrian = 0, Vehicle = 1, Other = 2 };
enum class Algorithm : int { Footprint = 0, RawFootprint = 1, Radial = 2 };
enum class Severity : int { Clear = 0, Caution = 1, Warning = 2, Critical = 3 };

struct Config {
  double vehicle_length_m = 8.0, vehicle_width_m = 2.5;
  double max_ego_age_s = 0.2, track_timeout_s = 0.7, association_gate_m = 2.5;
  double velocity_alpha = 0.6, min_confidence = 0.35, horizon_s = 8.0;
  double critical_s = 1.5, warning_s = 3.0, caution_s = 5.0, pedestrian_margin_s = 0.5;
  double lidar_gate_m = 1.5, lidar_weight = 0.7;
  double roi_x_min = -10.0, roi_x_max = 25.0, roi_y_min = -6.0, roi_y_max = 6.0;
  void validate() const;
};

struct EgoState { double timestamp, x, y, yaw, speed; };
struct Point { double x, y; };
struct Detection {
  ObjectType label;
  double confidence;
  std::array<double, 4> bbox;
  double x, y;
};
struct Object {
  std::uint64_t track_id;
  Detection detection;
  std::optional<double> relative_vx, relative_vy, ttc_s;
  Severity severity;
  bool in_region, tracked, fused;
};
struct Result { bool stale_ego = false; std::vector<Object> objects; };

double object_radius(ObjectType label);
std::optional<double> time_to_collision(double x, double y, double vx, double vy,
                                      double length, double width, double radius, double horizon = 8.0);
std::optional<double> radial_time_to_collision(double x, double y, double vx, double vy,
                                             double length, double width, double radius, double horizon = 8.0);
Severity severity(std::optional<double> ttc, ObjectType label, const Config& config);

// A pipeline is stateful. Call from one thread or synchronize externally.
class Pipeline {
 public:
  explicit Pipeline(Config config = {}, Algorithm algorithm = Algorithm::Footprint);
  Result process(double timestamp, const std::vector<Detection>& detections, const EgoState& ego,
                 const std::vector<Point>& lidar_points = {}, std::optional<double> lidar_timestamp = std::nullopt);

 private:
  struct Track {
    std::uint64_t id;
    ObjectType label;
    double x, y, timestamp, vx = 0, vy = 0;
    std::uint64_t hits = 1;
  };
  Config config_;
  Algorithm algorithm_;
  std::map<std::uint64_t, Track> tracks_;
  std::uint64_t next_id_ = 1;
  std::optional<double> last_timestamp_;
};

}  // namespace blindspot
