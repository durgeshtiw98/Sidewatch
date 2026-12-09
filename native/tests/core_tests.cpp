#include "blindspot/core.hpp"
#include "blindspot/c_api.h"

#include <cmath>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>

using namespace blindspot;
namespace {
void require(bool condition, const std::string& message) {
  if (!condition) throw std::runtime_error(message);
}
void near(std::optional<double> actual, double expected) {
  require(actual.has_value() && std::abs(*actual-expected) < 1e-8, "Unexpected TTC");
}
Detection detection(double x, double y = 0) { return {ObjectType::Pedestrian, .9, {0, 0, 20, 40}, x, y}; }
template <class Function> void rejects(Function function) {
  bool rejected = false;
  try { function(); } catch (const std::invalid_argument&) { rejected = true; }
  require(rejected, "Expected invalid_argument");
}
std::optional<double> reference(double x, double y, double vx, double vy, double radius) {
  const auto inside = [=](double t) {
    return -8-radius-1e-10 <= x+vx*t && x+vx*t <= radius+1e-10 &&
           -1.25-radius-1e-10 <= y+vy*t && y+vy*t <= 1.25+radius+1e-10;
  };
  if (inside(0)) return 0;
  std::vector<double> events;
  if (vx) { events.push_back((-8-radius-x)/vx); events.push_back((radius-x)/vx); }
  if (vy) { events.push_back((-1.25-radius-y)/vy); events.push_back((1.25+radius-y)/vy); }
  std::optional<double> result;
  for (const auto t : events) if (0 <= t && t <= 8 && inside(t) && (!result || t < *result)) result = t;
  return result;
}
void geometry_tests() {
  near(time_to_collision(10, 0, -5, 0, 8, 2.5, .35), 1.93);
  near(time_to_collision(-4, 5, 0, -1, 8, 2.5, .35), 3.4);
  require(!time_to_collision(10, 4, -5, 0, 8, 2.5, .35), "Near miss must be clear");
  near(time_to_collision(.35+2e-9, 0, -5e-10, 0, 8, 2.5, .35), 4);
  require(radial_time_to_collision(10, 4, -5, 0, 8, 2.5, .35).has_value(), "Radial baseline assumption");
  rejects([] { time_to_collision(std::numeric_limits<double>::quiet_NaN(), 0, 0, 0, 8, 2.5, .35); });
  std::mt19937 generator(712);
  std::uniform_real_distribution<double> position(-30, 30), velocity(-10, 10);
  for (int i = 0; i < 10000; ++i) {
    const double x = position(generator), y = position(generator), vx = velocity(generator), vy = velocity(generator);
    const auto expected = reference(x, y, vx, vy, .35);
    const auto actual = time_to_collision(x, y, vx, vy, 8, 2.5, .35);
    require(actual.has_value() == expected.has_value(), "Random reference collision disagreement");
    if (expected) near(actual, *expected);
  }
}
void tracking_tests() {
  Pipeline pipeline;
  const auto first = pipeline.process(0, {detection(10)}, {0, 0, 0, 0, 5});
  const auto second = pipeline.process(.1, {detection(9.5)}, {.1, .5, 0, 0, 5});
  require(first.objects[0].track_id == second.objects[0].track_id, "Track identity");
  require(!first.objects[0].ttc_s && !first.objects[0].tracked, "Warmup");
  near(second.objects[0].ttc_s, 1.83);
  require(second.objects[0].severity == Severity::Critical, "Pedestrian margin");
  rejects([&] { pipeline.process(.1, {}, {.1, .5, 0, 0, 5}); });
  require(pipeline.process(1, {}, {.1, .5, 0, 0, 5}).stale_ego, "Stale ego rejection");
  near(pipeline.process(.2, {detection(9)}, {.2, 1, 0, 0, 5}).objects[0].ttc_s, 1.73);
  for (const auto algorithm : {Algorithm::Footprint, Algorithm::RawFootprint, Algorithm::Radial}) {
    Pipeline subject({}, algorithm);
    near(subject.process(0, {detection(-4)}, {0, 0, 0, 0, 0}).objects[0].ttc_s, 0);
  }
  Config bad; bad.velocity_alpha = 0;
  rejects([&] { Pipeline invalid(bad); });
  rejects([] { Pipeline invalid({}, static_cast<Algorithm>(99)); });
}
void lidar_tests() {
  Pipeline pipeline;
  const auto fused = pipeline.process(0, {detection(10), detection(10.4)}, {0, 0, 0, 0, 0}, {{10.35, 0}}, 0);
  require(!fused.objects[0].fused && fused.objects[1].fused, "Global nearest LiDAR matching");
  rejects([&] { pipeline.process(1, {}, {1, 0, 0, 0, 0}, {{NAN, 0}}, 1); });
  require(!pipeline.process(.1, {}, {.1, 0, 0, 0, 0}).stale_ego, "Rejected frame must not consume timestamp");
}
void c_api_tests() {
  bs_config config{8, 2.5, .2, .7, 2.5, .6, .35, 8, 1.5, 3, 5, .5, 1.5, .7, -10, 25, -6, 6};
  char error[128]{};
  void* handle = bs_create(&config, 0, error, sizeof(error));
  require(handle != nullptr, "C ABI construction");
  const bs_ego ego{0, 0, 0, 0, 5};
  const bs_detection input{0, .9, {0, 0, 20, 40}, 10, 0};
  bs_object output{}; bs_result result{};
  require(bs_process(handle, 0, &ego, &input, 1, nullptr, 0, 0, 0, &output, 0, &result, error, sizeof(error)) == -1,
          "C ABI rejects insufficient capacity before advancing state");
  require(bs_process(handle, 0, &ego, &input, 1, nullptr, 0, 0, 0, &output, 1, &result, error, sizeof(error)) == 0,
          "C ABI valid retry");
  require(result.object_count == 1 && !output.ttc_valid && !output.velocity_valid, "C ABI optional values");
  require(bs_abi_size(4) == sizeof(bs_object) && bs_api_version() == 1, "ABI layout/version");
  bs_destroy(handle);
  require(bs_create(&config, 99, error, sizeof(error)) == nullptr, "C ABI contains construction errors");
  bs_destroy(nullptr);
}
}  // namespace

int main() {
  try {
    geometry_tests(); tracking_tests(); lidar_tests(); c_api_tests();
    std::cout << "Native geometry (10,000 reference cases), tracking, LiDAR and C ABI checks passed\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
