// Copyright 2026 Ekumen Inc.
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace andino_rl_nav2_controller::test {

/// One case of a fixture file: its name and the values of each `<keyword> <values...>` line.
/// Repeated keywords (e.g. `tangent`) keep every occurrence in order.
struct FixtureCase {
  std::string name;
  std::multimap<std::string, std::vector<double>> lines;

  const std::vector<double>& get(const std::string& key) const {
    const auto it = lines.find(key);
    if (it == lines.end()) {
      throw std::runtime_error("case " + name + " has no '" + key + "' line");
    }
    return it->second;
  }

  std::vector<std::vector<double>> getAll(const std::string& key) const {
    std::vector<std::vector<double>> out;
    const auto range = lines.equal_range(key);
    for (auto it = range.first; it != range.second; ++it) {
      out.push_back(it->second);
    }
    return out;
  }
};

inline std::string scientific(double value) {
  std::ostringstream ss;
  ss << std::scientific << std::setprecision(3) << value;
  return ss.str();
}

/// Parses a fixture written by training/tools/make_parity_fixtures.py.
inline std::vector<FixtureCase> loadFixture(const std::string& file_name) {
  const std::string path = std::string(TEST_DATA_DIR) + "/" + file_name;
  std::ifstream in(path);
  if (!in) {
    throw std::runtime_error("cannot open " + path);
  }
  std::vector<FixtureCase> cases;
  std::string line;
  while (std::getline(in, line)) {
    if (line.empty() || line[0] == '#') {
      continue;
    }
    std::istringstream ss(line);
    std::string key;
    ss >> key;
    if (key == "case") {
      cases.push_back({});
      ss >> cases.back().name;
      continue;
    }
    if (cases.empty()) {
      throw std::runtime_error("line before the first case in " + path);
    }
    std::vector<double> values;
    std::string token;
    while (ss >> token) {
      char* end = nullptr;
      values.push_back(std::strtod(token.c_str(), &end));
      if (end != token.c_str() + token.size()) {
        throw std::runtime_error("bad number '" + token + "' in " + path + ": " + line);
      }
    }
    if ((key == "raw" || key == "out" || key == "path") && values.size() % 2 != 0) {
      throw std::runtime_error("odd number of coordinates on '" + key + "' line in " + path);
    }
    cases.back().lines.emplace(key, std::move(values));
  }
  return cases;
}

}  // namespace andino_rl_nav2_controller::test
