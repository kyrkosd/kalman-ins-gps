#pragma once
#include <Eigen/Dense>

// 4-element state vector: [px, py, vx, vy]
using StateVec = Eigen::Vector4d;

// 4x4 state covariance / state transition matrix
using StateMat = Eigen::Matrix4d;

// 2-element measurement vector: [gps_px, gps_py]
using MeasVec = Eigen::Vector2d;

// 2x2 measurement noise covariance
using MeasMat = Eigen::Matrix2d;

// 2x4 measurement matrix H (maps state -> measurement space)
using MeasStateMap = Eigen::Matrix<double, 2, 4>;

// 4x2 control input matrix B
using ControlMat = Eigen::Matrix<double, 4, 2>;

// 2-element control input: [ax, ay]
using ControlVec = Eigen::Vector2d;
