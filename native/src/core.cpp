#include "blindspot/core.hpp"

#include <algorithm>
#include <cmath>
#include <initializer_list>
#include <stdexcept>
#include <tuple>

namespace blindspot {
namespace {
void finite(std::initializer_list<double> values) {
  for (const double value : values) {
    if (!std::isfinite(value)) throw std::invalid_argument("Expected finite numeric values");
  }
}
void geometry(double x, double y, double vx, double vy, double length, double width,
              double radius, double horizon) {
  finite({x, y, vx, vy, length, width, radius, horizon});
  if (length <= 0 || width <= 0 || radius < 0 || horizon <= 0)
    throw std::invalid_argument("Invalid collision geometry");
}
bool occupied(double x, double y, double length, double width, double radius) {
  return -length-radius <= x && x <= radius && std::abs(y) <= width/2+radius;
}
void validate_detection(const Detection& detection) {
  object_radius(detection.label);
  finite({detection.confidence, detection.x, detection.y, detection.bbox[0], detection.bbox[1],
          detection.bbox[2], detection.bbox[3]});
  if (detection.confidence < 0 || detection.confidence > 1 ||
      detection.bbox[2] <= detection.bbox[0] || detection.bbox[3] <= detection.bbox[1])
    throw std::invalid_argument("Invalid bounding box or confidence");
}
}  // namespace

void Config::validate() const {
  finite({vehicle_length_m, vehicle_width_m, max_ego_age_s, track_timeout_s, association_gate_m,
          velocity_alpha, min_confidence, horizon_s, critical_s, warning_s, caution_s,
          pedestrian_margin_s, lidar_gate_m, lidar_weight, roi_x_min, roi_x_max, roi_y_min, roi_y_max});
  if (vehicle_length_m <= 0 || vehicle_width_m <= 0 || max_ego_age_s <= 0 || track_timeout_s <= 0 ||
      association_gate_m <= 0 || horizon_s <= 0 || lidar_gate_m <= 0 || velocity_alpha <= 0 ||
      velocity_alpha > 1 || min_confidence < 0 || min_confidence > 1 || lidar_weight < 0 || lidar_weight > 1 ||
      !(0 < critical_s && critical_s <= warning_s && warning_s <= caution_s && caution_s <= horizon_s) ||
      pedestrian_margin_s < 0 || roi_x_min >= roi_x_max || roi_y_min >= roi_y_max)
    throw std::invalid_argument("Invalid pipeline configuration");
}

double object_radius(ObjectType label) {
  switch (label) {
    case ObjectType::Pedestrian: return 0.35;
    case ObjectType::Vehicle: return 1.0;
    case ObjectType::Other: return 0.4;
  }
  throw std::invalid_argument("Unknown object type");
}

std::optional<double> time_to_collision(double x, double y, double vx, double vy,
                                      double length, double width, double radius, double horizon) {
  geometry(x, y, vx, vy, length, width, radius, horizon);
  double entry = 0, leave = horizon;
  const std::array<std::array<double, 4>, 2> axes{{{x, vx, -length-radius, radius},
                                                {y, vy, -width/2-radius, width/2+radius}}};
  for (const auto& axis : axes) {
    const auto [pos, vel, low, high] = axis;
    if (vel == 0) {
      if (pos < low || pos > high) return std::nullopt;
      continue;
    }
    const double a = (low-pos)/vel, b = (high-pos)/vel;
    entry = std::max(entry, std::min(a, b));
    leave = std::min(leave, std::max(a, b));
    if (entry > leave) return std::nullopt;
  }
  return leave >= 0 ? std::optional<double>(entry) : std::nullopt;
}

std::optional<double> radial_time_to_collision(double x, double y, double vx, double vy,
                                             double length, double width, double radius, double horizon) {
  geometry(x, y, vx, vy, length, width, radius, horizon);
  if (occupied(x, y, length, width, radius)) return 0.0;
  const double distance = std::hypot(x, y);
  const double closing = -(x*vx+y*vy)/distance;
  if (closing <= 0) return std::nullopt;
  const double ttc = (distance-radius)/closing;
  return 0 <= ttc && ttc <= horizon ? std::optional<double>(ttc) : std::nullopt;
}

Severity severity(std::optional<double> ttc, ObjectType label, const Config& config) {
  if (!ttc) return Severity::Clear;
  const double margin = label == ObjectType::Pedestrian ? config.pedestrian_margin_s : 0;
  if (*ttc <= config.critical_s+margin) return Severity::Critical;
  if (*ttc <= config.warning_s+margin) return Severity::Warning;
  if (*ttc <= config.caution_s+margin) return Severity::Caution;
  return Severity::Clear;
}

Pipeline::Pipeline(Config config, Algorithm algorithm) : config_(config), algorithm_(algorithm) {
  config_.validate();
  if (algorithm != Algorithm::Footprint && algorithm != Algorithm::RawFootprint && algorithm != Algorithm::Radial)
    throw std::invalid_argument("Unknown TTC algorithm");
}

Result Pipeline::process(double timestamp, const std::vector<Detection>& detections, const EgoState& ego,
                         const std::vector<Point>& lidar_points, std::optional<double> lidar_timestamp) {
  finite({timestamp, ego.timestamp, ego.x, ego.y, ego.yaw, ego.speed});
  if (last_timestamp_ && timestamp <= *last_timestamp_)
    throw std::invalid_argument("Frame timestamps must strictly increase; reset pipeline for each replay");
  const auto& cfg = config_;
  const double age = timestamp-ego.timestamp;
  if (age < -1e-6 || age > cfg.max_ego_age_s) return {true, {}};
  const double c = std::cos(ego.yaw), s = std::sin(ego.yaw);
  const double pose_x = ego.x+ego.speed*c*age, pose_y = ego.y+ego.speed*s*age;
  finite({pose_x, pose_y});
  std::vector<Point> points;
  if (lidar_timestamp) {
    finite({*lidar_timestamp});
    for (const auto& point : lidar_points) {
      finite({point.x, point.y});
      if (std::abs(timestamp-*lidar_timestamp) <= 1e-6) points.push_back(point);
    }
  }
  std::vector<Detection> accepted;
  accepted.reserve(detections.size());
  for (const auto& detection : detections) {
    validate_detection(detection);
    if (detection.confidence >= cfg.min_confidence) accepted.push_back(detection);
  }
  using Pair = std::tuple<double, std::size_t, std::size_t>;
  std::vector<Pair> lidar_candidates;
  for (std::size_t di = 0; di < accepted.size(); ++di) {
    for (std::size_t pi = 0; pi < points.size(); ++pi) {
      const double distance = std::hypot(points[pi].x-accepted[di].x, points[pi].y-accepted[di].y);
      if (distance <= cfg.lidar_gate_m) lidar_candidates.emplace_back(distance, di, pi);
    }
  }
  std::sort(lidar_candidates.begin(), lidar_candidates.end());
  std::vector<std::optional<std::size_t>> lidar_matches(accepted.size());
  std::vector<bool> used_points(points.size(), false);
  for (const auto& [distance, di, pi] : lidar_candidates) {
    (void)distance;
    if (!lidar_matches[di] && !used_points[pi]) {
      lidar_matches[di] = pi;
      used_points[pi] = true;
    }
  }
  struct Observation { Detection detection; double wx, wy; bool fused; };
  std::vector<Observation> observations;
  observations.reserve(accepted.size());
  for (std::size_t i = 0; i < accepted.size(); ++i) {
    auto detection = accepted[i];
    if (lidar_matches[i]) {
      const auto point = points[*lidar_matches[i]];
      detection.x = (1-cfg.lidar_weight)*detection.x+cfg.lidar_weight*point.x;
      detection.y = (1-cfg.lidar_weight)*detection.y+cfg.lidar_weight*point.y;
    }
    const double wx = pose_x+c*detection.x-s*detection.y, wy = pose_y+s*detection.x+c*detection.y;
    finite({wx, wy});
    observations.push_back({detection, wx, wy, lidar_matches[i].has_value()});
  }
  // No timestamp or track mutation until the complete input batch is validated.
  last_timestamp_ = timestamp;
  for (auto it = tracks_.begin(); it != tracks_.end();) {
    if (timestamp-it->second.timestamp > cfg.track_timeout_s) it = tracks_.erase(it);
    else ++it;
  }
  using Match = std::tuple<double, std::size_t, std::uint64_t>;
  std::vector<Match> candidates;
  for (std::size_t i = 0; i < observations.size(); ++i) {
    const auto& observation = observations[i];
    for (const auto& [id, track] : tracks_) {
      if (observation.detection.label != track.label) continue;
      const double dt = timestamp-track.timestamp;
      const double distance = std::hypot(observation.wx-track.x-track.vx*dt, observation.wy-track.y-track.vy*dt);
      if (distance <= cfg.association_gate_m) candidates.emplace_back(distance, i, id);
    }
  }
  std::sort(candidates.begin(), candidates.end());
  std::vector<std::optional<std::uint64_t>> matches(observations.size());
  std::map<std::uint64_t, bool> used;
  for (const auto& [distance, i, id] : candidates) {
    (void)distance;
    if (!matches[i] && !used[id]) { matches[i] = id; used[id] = true; }
  }
  Result result;
  result.objects.reserve(observations.size());
  for (std::size_t i = 0; i < observations.size(); ++i) {
    const auto& observation = observations[i];
    const auto& detection = observation.detection;
    Track* track;
    if (matches[i]) {
      track = &tracks_.at(*matches[i]);
      const double dt = timestamp-track->timestamp;
      const double vx = (observation.wx-track->x)/dt, vy = (observation.wy-track->y)/dt;
      const double alpha = track->hits > 1 && algorithm_ != Algorithm::RawFootprint ? cfg.velocity_alpha : 1;
      track->vx = alpha*vx+(1-alpha)*track->vx;
      track->vy = alpha*vy+(1-alpha)*track->vy;
      track->x = observation.wx; track->y = observation.wy; track->timestamp = timestamp; ++track->hits;
    } else {
      const auto id = next_id_++;
      auto insertion = tracks_.emplace(id, Track{id, detection.label, observation.wx, observation.wy, timestamp});
      track = &insertion.first->second;
    }
    const double world_vx = track->vx-ego.speed*c, world_vy = track->vy-ego.speed*s;
    const double rvx = c*world_vx+s*world_vy, rvy = -s*world_vx+c*world_vy;
    const double radius = object_radius(detection.label);
    std::optional<double> ttc;
    if (occupied(detection.x, detection.y, cfg.vehicle_length_m, cfg.vehicle_width_m, radius)) ttc = 0;
    if (track->hits >= 2) {
      const auto estimator = algorithm_ == Algorithm::Radial ? radial_time_to_collision : time_to_collision;
      ttc = estimator(detection.x, detection.y, rvx, rvy, cfg.vehicle_length_m, cfg.vehicle_width_m, radius, cfg.horizon_s);
    }
    const bool in_region = cfg.roi_x_min <= detection.x && detection.x <= cfg.roi_x_max &&
                           cfg.roi_y_min <= detection.y && detection.y <= cfg.roi_y_max;
    result.objects.push_back({track->id, detection,
      track->hits >= 2 ? std::optional<double>(rvx) : std::nullopt,
      track->hits >= 2 ? std::optional<double>(rvy) : std::nullopt, ttc,
      in_region ? severity(ttc, detection.label, cfg) : Severity::Clear,
      in_region, track->hits >= 2, observation.fused});
  }
  return result;
}
}  // namespace blindspot
