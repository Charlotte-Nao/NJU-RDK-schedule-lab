// Copyright (c) 2024, www.guyuehome.com
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "line_follower_aliyun/line_follower_aliyun.h"

#include <fstream>
#include <string>
#include <opencv2/opencv.hpp>

#include "dnn_node/util/image_proc.h"
#include "hobot_cv/hobotcv_imgproc.h"

//
#include <queue>
#include <tf2/LinearMath/Quaternion.h>
#include <tf2/LinearMath/Matrix3x3.h>
#include "geometry_msgs/msg/quaternion.hpp"
#include "nav_msgs/msg/odometry.hpp"
typedef struct
{
  float roll;
  float pitch;
  float yaw;
} DataImu;
enum
{
  DIRECTION_LEFT = 0,
  DIRECTION_RIGHT = 1,
  DIRECTION_FRONT = 2,
};
//
float turning_vth_ = 1.0;
float go_time_ = 2.3;
std::string data_path_ = "/userdata/dev_ws/src/line_follower_aliyun/dev_front/parse_res.txt";
float line_follow_linear_speed_ = 0.1;
float cross_detect_y_threshold_ = 0.0;
float turning_target_angle_ = 1.57;
float turning_finish_tolerance_ = 0.1;
float go_time_per_cycle_ = 0.035;
float line_center_x_ = 320.0;
float angular_gain_divisor_ = 200.0;
int roi_left_ = 0;
int roi_top_ = 128;
int roi_right_ = 640;
int roi_bottom_ = 352;
int input_width_ = 224;
int input_height_ = 224;
std::string cmd_vel_topic_ = "cmd_vel";
std::string image_topic_ = "hbmem_img";
std::string odom_topic_ = "odom";
float finish_x_threshold_ = 0.0;
float finish_y_threshold_ = 0.0;
float relate_cross_detect_y_threshold_ = -60.0;
float relate_finish_x_threshold_ = 230.0;
float relate_finish_y_threshold_ = 50.0;
int base_frame_count_ = 50;
int frame_count_ = 0;
float sum_x_ = 0.0;
float sum_y_ = 0.0;
float base_x_ = 320.0;
float base_y_ = 0.0;
bool base_calibrated_ = false;
DataImu rpy[2];
bool IsTurn, IsGo, IsStop;
float GoedTime;
std::queue<std::string> stringQueue;
rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr odom_subscription_;
void odom_callback(const nav_msgs::msg::Odometry::SharedPtr msg);
//
void prepare_nv12_tensor_without_padding(const char *image_data,
                                         int image_height,
                                         int image_width,
                                         hbDNNTensor *tensor)
{
  auto &properties = tensor->properties;
  properties.tensorType = HB_DNN_IMG_TYPE_NV12;
  properties.tensorLayout = HB_DNN_LAYOUT_NCHW;
  auto &valid_shape = properties.validShape;
  valid_shape.numDimensions = 4;
  valid_shape.dimensionSize[0] = 1;
  valid_shape.dimensionSize[1] = 3;
  valid_shape.dimensionSize[2] = image_height;
  valid_shape.dimensionSize[3] = image_width;

  auto &aligned_shape = properties.alignedShape;
  aligned_shape = valid_shape;

  int32_t image_length = image_height * image_width * 3 / 2;

  hbSysAllocCachedMem(&tensor->sysMem[0], image_length);
  memcpy(tensor->sysMem[0].virAddr, image_data, image_length);

  hbSysFlushMem(&(tensor->sysMem[0]), HB_SYS_MEM_CACHE_CLEAN);
}

void prepare_nv12_tensor_without_padding(int image_height,
                                         int image_width,
                                         hbDNNTensor *tensor)
{
  auto &properties = tensor->properties;
  properties.tensorType = HB_DNN_IMG_TYPE_NV12;
  properties.tensorLayout = HB_DNN_LAYOUT_NCHW;

  auto &valid_shape = properties.validShape;
  valid_shape.numDimensions = 4;
  valid_shape.dimensionSize[0] = 1;
  valid_shape.dimensionSize[1] = 3;
  valid_shape.dimensionSize[2] = image_height;
  valid_shape.dimensionSize[3] = image_width;

  auto &aligned_shape = properties.alignedShape;
  int32_t w_stride = ALIGN_16(image_width);
  aligned_shape.numDimensions = 4;
  aligned_shape.dimensionSize[0] = 1;
  aligned_shape.dimensionSize[1] = 3;
  aligned_shape.dimensionSize[2] = image_height;
  aligned_shape.dimensionSize[3] = w_stride;

  int32_t image_length = image_height * w_stride * 3 / 2;
  hbSysAllocCachedMem(&tensor->sysMem[0], image_length);
}

LineFollowerPerceptionNode::LineFollowerPerceptionNode(const std::string &node_name,
                                                       const NodeOptions &options)
    : DnnNode(node_name, options)
{
  this->declare_parameter("model_path", "/userdata/dev_ws/src/line_follower_aliyun/model/resnet50_224x224_nv12_maze.bin");
  this->declare_parameter("model_name", "resnet18_224x224_nv12");
  this->declare_parameter("go_time", 2.3);
  this->declare_parameter("turning_vth", 1.0);
  this->declare_parameter("data_path", "/userdata/dev_ws/src/line_follower_aliyun/dev_front/parse_res.txt");
  this->declare_parameter("line_follow_linear_speed", 0.1);
  this->declare_parameter("relate_cross_detect_y_threshold", -60.0);
  this->declare_parameter("turning_target_angle", 1.57);
  this->declare_parameter("turning_finish_tolerance", 0.1);
  this->declare_parameter("go_time_per_cycle", 0.035);
  this->declare_parameter("line_center_x", 320.0);
  this->declare_parameter("angular_gain_divisor", 200.0);
  this->declare_parameter("roi_left", 0);
  this->declare_parameter("roi_top", 128);
  this->declare_parameter("roi_right", 640);
  this->declare_parameter("roi_bottom", 352);
  this->declare_parameter("input_width", 224);
  this->declare_parameter("input_height", 224);
  this->declare_parameter("cmd_vel_topic", "cmd_vel");
  this->declare_parameter("image_topic", "hbmem_img");
  this->declare_parameter("relate_finish_x_threshold", 230.0);
  this->declare_parameter("relate_finish_y_threshold", 50.0);
  this->declare_parameter("base_frame_count", 50);
  this->declare_parameter("odom_topic", "odom");
  if (GetParams() == false)
  {
    RCLCPP_ERROR(this->get_logger(), "LineFollowerPerceptionNode GetParams() failed\n\n");
    return;
  }

  if (Init() != 0)
  {
    RCLCPP_ERROR(rclcpp::get_logger("LineFollowerPerceptionNode"), "Init failed!");
  }

  publisher_ =
      this->create_publisher<geometry_msgs::msg::Twist>(cmd_vel_topic_, 5);
  subscriber_ =
      this->create_subscription<hbm_img_msgs::msg::HbmMsg1080P>(
          image_topic_,
          rclcpp::SensorDataQoS(),
          std::bind(&LineFollowerPerceptionNode::subscription_callback,
                    this,
                    std::placeholders::_1));
  //
  IsTurn = false;
  IsGo = false;
  IsStop = false;
  odom_subscription_ = this->create_subscription<nav_msgs::msg::Odometry>(odom_topic_, 10, std::bind(&odom_callback, std::placeholders::_1));
  std::ifstream file(data_path_); // 替换为您的文件名
  if (!file.is_open())
  {
    std::cerr << "Failed to open file" << std::endl;
  }
  std::string line;
  while (std::getline(file, line))
  {
    std::istringstream iss(line);
    char delimiter = '-'; // 定义分隔符
    std::string before, after;
    // 读取"-"前的部分
    if (std::getline(iss, before, delimiter))
    {
      // 读取"-"后的部分
      std::getline(iss, after);
      // 移除前后空格
      before.erase(0, before.find_first_not_of(" \t\n\r\f\v"));
      before.erase(before.find_last_not_of(" \t\n\r\f\v") + 1);
      after.erase(0, after.find_first_not_of(" \t\n\r\f\v"));
      after.erase(after.find_last_not_of(" \t\n\r\f\v") + 1);
      stringQueue.push(after);
    }
  }
  //
}

LineFollowerPerceptionNode::~LineFollowerPerceptionNode()
{
}

bool LineFollowerPerceptionNode::GetParams()
{
  auto parameters_client =
      std::make_shared<rclcpp::SyncParametersClient>(this);
  auto parameters = parameters_client->get_parameters(
      {"model_path", "model_name", "go_time", "turning_vth", "data_path",
       "line_follow_linear_speed", "relate_cross_detect_y_threshold", "turning_target_angle",
       "turning_finish_tolerance", "go_time_per_cycle", "line_center_x",
       "angular_gain_divisor", "roi_left", "roi_top", "roi_right", "roi_bottom",
        "input_width", "input_height", "cmd_vel_topic", "image_topic", "odom_topic",
         "relate_finish_x_threshold",
        "relate_finish_y_threshold", "base_frame_count"});
  return AssignParams(parameters);
}

bool LineFollowerPerceptionNode::AssignParams(
    const std::vector<rclcpp::Parameter> &parameters)
{
  for (auto &parameter : parameters)
  {
    if (parameter.get_name() == "model_path")
    {
      model_path_ = parameter.value_to_string();
    }
    else if (parameter.get_name() == "model_name")
    {
      model_name_ = parameter.value_to_string();
    }
    else if (parameter.get_name() == "go_time")
    {
      go_time_ = parameter.as_double();
    }
    else if (parameter.get_name() == "turning_vth")
    {
      turning_vth_ = parameter.as_double();
    }
    else if (parameter.get_name() == "data_path")
    {
      data_path_ = parameter.value_to_string();
    }
    else if (parameter.get_name() == "line_follow_linear_speed")
    {
      line_follow_linear_speed_ = parameter.as_double();
    }
   else if (parameter.get_name() == "relate_cross_detect_y_threshold")
    {
      relate_cross_detect_y_threshold_ = parameter.as_double();
    }
    else if (parameter.get_name() == "turning_target_angle")
    {
      turning_target_angle_ = parameter.as_double();
    }
    else if (parameter.get_name() == "turning_finish_tolerance")
    {
      turning_finish_tolerance_ = parameter.as_double();
    }
    else if (parameter.get_name() == "go_time_per_cycle")
    {
      go_time_per_cycle_ = parameter.as_double();
    }
    else if (parameter.get_name() == "line_center_x")
    {
      line_center_x_ = parameter.as_double();
    }
    else if (parameter.get_name() == "angular_gain_divisor")
    {
      angular_gain_divisor_ = parameter.as_double();
    }
    else if (parameter.get_name() == "roi_left")
    {
      roi_left_ = parameter.as_int();
    }
    else if (parameter.get_name() == "roi_top")
    {
      roi_top_ = parameter.as_int();
    }
    else if (parameter.get_name() == "roi_right")
    {
      roi_right_ = parameter.as_int();
    }
    else if (parameter.get_name() == "roi_bottom")
    {
      roi_bottom_ = parameter.as_int();
    }
    else if (parameter.get_name() == "input_width")
    {
      input_width_ = parameter.as_int();
    }
    else if (parameter.get_name() == "input_height")
    {
      input_height_ = parameter.as_int();
    }
    else if (parameter.get_name() == "cmd_vel_topic")
    {
      cmd_vel_topic_ = parameter.value_to_string();
    }
    else if (parameter.get_name() == "image_topic")
    {
      image_topic_ = parameter.value_to_string();
    }
    else if (parameter.get_name() == "odom_topic")
    {
      odom_topic_ = parameter.value_to_string();
    }
    else if (parameter.get_name() == "relate_finish_x_threshold")
    {
      relate_finish_x_threshold_ = parameter.as_double();
    }
    else if (parameter.get_name() == "relate_finish_y_threshold")
    {
      relate_finish_y_threshold_ = parameter.as_double();
    }
    else if (parameter.get_name() == "base_frame_count")
    {
  base_frame_count_ = parameter.as_int();
    }
    else
    {
      RCLCPP_WARN(this->get_logger(), "Invalid parameter name: %s",
                  parameter.get_name().c_str());
    }
  }
  RCLCPP_INFO(this->get_logger(), "model_path: %s", model_path_.c_str());
  RCLCPP_INFO(this->get_logger(), "model_name: %s", model_name_.c_str());
  RCLCPP_INFO(this->get_logger(), "go_time: %f", go_time_);
  RCLCPP_INFO(this->get_logger(), "turning_vth: %f", turning_vth_);
  RCLCPP_INFO(this->get_logger(), "data_path: %s", data_path_.c_str());
  RCLCPP_INFO(this->get_logger(), "line_follow_linear_speed: %f", line_follow_linear_speed_);
  RCLCPP_INFO(this->get_logger(), "relate_cross_detect_y_threshold: %f", relate_cross_detect_y_threshold_);
  RCLCPP_INFO(this->get_logger(), "turning_target_angle: %f", turning_target_angle_);
  RCLCPP_INFO(this->get_logger(), "turning_finish_tolerance: %f", turning_finish_tolerance_);
  RCLCPP_INFO(this->get_logger(), "go_time_per_cycle: %f", go_time_per_cycle_);
  RCLCPP_INFO(this->get_logger(), "line_center_x: %f", line_center_x_);
  RCLCPP_INFO(this->get_logger(), "angular_gain_divisor: %f", angular_gain_divisor_);
  RCLCPP_INFO(this->get_logger(), "roi: left=%d top=%d right=%d bottom=%d", roi_left_, roi_top_, roi_right_, roi_bottom_);
  RCLCPP_INFO(this->get_logger(), "input_width: %d", input_width_);
  RCLCPP_INFO(this->get_logger(), "input_height: %d", input_height_);
  RCLCPP_INFO(this->get_logger(), "cmd_vel_topic: %s", cmd_vel_topic_.c_str());
  RCLCPP_INFO(this->get_logger(), "image_topic: %s", image_topic_.c_str());
  RCLCPP_INFO(this->get_logger(), "relate_finish_x_threshold: %f", relate_finish_x_threshold_);
  RCLCPP_INFO(this->get_logger(), "relate_finish_y_threshold: %f", relate_finish_y_threshold_);
  RCLCPP_INFO(this->get_logger(), "base_frame_count: %d", base_frame_count_);
  RCLCPP_INFO(this->get_logger(), "odom_topic: %s", odom_topic_.c_str());
  return true;
}

int LineFollowerPerceptionNode::SetNodePara()
{
  if (!dnn_node_para_ptr_)
  {
    return -1;
  }
  RCLCPP_INFO(rclcpp::get_logger("LineFollowerPerceptionNode"), "path:%s\n", model_path_.c_str());
  RCLCPP_INFO(rclcpp::get_logger("LineFollowerPerceptionNode"), "name:%s\n", model_name_.c_str());
  dnn_node_para_ptr_->model_file = model_path_;
  dnn_node_para_ptr_->model_name = model_name_;
  dnn_node_para_ptr_->model_task_type = model_task_type_;
  dnn_node_para_ptr_->task_num = 4;
  return 0;
}

//
double arcLimit(double arc)
{
  if (arc < -M_PI)
    arc += 2 * M_PI;
  else if (arc > M_PI)
    arc -= 2 * M_PI;
  return arc;
}
double findInferiorArc(double angle1, double angle2)
{
  angle1 = arcLimit(angle1);
  angle2 = arcLimit(angle2);
  double diff;
  if (angle1 > angle2)
  {
    diff = angle1 - angle2;
  }
  else
  {
    diff = angle2 - angle1;
  }
  if (diff > M_PI)
    diff = 2 * M_PI - diff;
  return diff;
}
//

int LineFollowerPerceptionNode::PostProcess(
    const std::shared_ptr<DnnNodeOutput> &outputs)
{

  std::shared_ptr<LineCoordinateParser> line_coordinate_parser =
      std::make_shared<LineCoordinateParser>();

  std::shared_ptr<LineCoordinateResult> result =
      std::make_shared<LineCoordinateResult>();

  line_coordinate_parser->Parse(result, outputs->output_tensors[0]);

  int x = result->x;
  int y = result->y;
  int current_direction = DIRECTION_FRONT;
  if (!stringQueue.empty())
  {
    try
    {
      current_direction = std::stoi(stringQueue.front());
    }
    catch (...)
    {
      current_direction = DIRECTION_FRONT;
    }
  }

  RCLCPP_INFO(rclcpp::get_logger("LineFollowerPerceptionNode"),
              "post coor x: %d    y:%d", x, y);
  auto message = geometry_msgs::msg::Twist();
  message.linear.y = 0.0;
  message.linear.z = 0.0;
  message.angular.x = 0.0;
  message.angular.y = 0.0;
  if (!base_calibrated_)
{
  frame_count_++;
  if (frame_count_ <= base_frame_count_)
  {
    sum_x_ += x;
    sum_y_ += y;
    float angular_z = -1.0 * (x - line_center_x_) / angular_gain_divisor_;
    message.linear.x = line_follow_linear_speed_;
    message.angular.z = angular_z;
    publisher_->publish(message);
    return 0;
  }
  base_x_ = sum_x_ / base_frame_count_;
  base_y_ = sum_y_ / base_frame_count_;
  cross_detect_y_threshold_ = base_y_ + relate_cross_detect_y_threshold_;
  finish_x_threshold_       = base_x_ + relate_finish_x_threshold_;
  finish_y_threshold_       = base_y_ + relate_finish_y_threshold_;
  base_calibrated_ = true;
  RCLCPP_INFO(rclcpp::get_logger("LineFollowerPerceptionNode"),
              "Calibration done: base_x=%.1f base_y=%.1f "
              "cross_thresh=%.1f finish_x_thresh=%.1f finish_y_thresh=%.1f",
              base_x_, base_y_, cross_detect_y_threshold_,
              finish_x_threshold_, finish_y_threshold_);
}
  if (IsStop == true)
  { // 已停车，永久保持零速
    message.linear.x = 0.0;
    message.angular.z = 0.0;
    publisher_->publish(message);
  }
  else if (x > finish_x_threshold_ && y > finish_y_threshold_
           && IsTurn == false && IsGo == false && stringQueue.empty())
  { // 终点检测：x 和 y 均极大，且所有岔路口已执行完毕 → 停车
    IsStop = true;
    message.linear.x = 0.0;
    message.angular.z = 0.0;
    publisher_->publish(message);
    RCLCPP_INFO(rclcpp::get_logger("LineFollowerPerceptionNode"),
                "Finish detected! x: %d y: %d, robot stopped.", x, y);
  }
  else if (y < cross_detect_y_threshold_ && IsTurn == false && IsGo == false)
  { // 首次识别到岔路口 先直行
    IsGo = true;
    message.linear.x = line_follow_linear_speed_;
    message.angular.z = 0;
    publisher_->publish(message);
  }
  else if (IsGo == true)
  { // 直行中
    GoedTime += go_time_per_cycle_;
    message.linear.x = line_follow_linear_speed_;
    message.angular.z = 0;
    if (GoedTime > go_time_)
    { // 直行时间到 判断左转、右转或直行
      IsGo = false;
      GoedTime = 0;
      if (current_direction == DIRECTION_LEFT)
      { // 左转
        rpy[1].yaw = rpy[0].yaw + turning_target_angle_;
        message.linear.x = 0;
        message.angular.z = turning_vth_;
        IsTurn = true;
      }
      else if (current_direction == DIRECTION_RIGHT)
      { // 右转
        rpy[1].yaw = rpy[0].yaw - turning_target_angle_;
        message.linear.x = 0;
        message.angular.z = -turning_vth_;
        IsTurn = true;
      }
      else
      { // 直行
        if (!stringQueue.empty())
        {
          stringQueue.pop();
        }
      }
    }
    publisher_->publish(message);
  }
  else if (IsTurn == true)
  { // 转弯中
    message.linear.x = 0;
    if (current_direction == DIRECTION_LEFT)
    {
      message.angular.z = turning_vth_;
    }
    else
    {
      message.angular.z = -turning_vth_;
    }
    if (findInferiorArc(rpy[1].yaw, rpy[0].yaw) < turning_finish_tolerance_)
    { // 转弯结束
      IsTurn = false;
      if (!stringQueue.empty())
      {
        stringQueue.pop();
      }
      message.angular.z = 0.0;
    }
    publisher_->publish(message);
  }
  else
  { // 循线
    float angular_z = -1.0 * (x - line_center_x_) / angular_gain_divisor_;
    message.linear.x = line_follow_linear_speed_;
    message.angular.z = angular_z;
    publisher_->publish(message);
  }
  return 0;
}

//
void odom_callback(
    const nav_msgs::msg::Odometry::SharedPtr msg)
{
  if (!msg || !rclcpp::ok())
  {
    return;
  }
  tf2::Quaternion q(msg->pose.pose.orientation.x, msg->pose.pose.orientation.y, msg->pose.pose.orientation.z, msg->pose.pose.orientation.w);
  double roll, pitch, yaw;
  tf2::Matrix3x3 m(q);
  m.getRPY(roll, pitch, yaw);
  rpy[0].roll = roll;
  rpy[0].pitch = pitch;
  rpy[0].yaw = yaw;
}
//

void LineFollowerPerceptionNode::subscription_callback(
    const hbm_img_msgs::msg::HbmMsg1080P::SharedPtr msg)
{

  if (!msg || !rclcpp::ok())
  {
    return;
  }
  std::stringstream ss;
  ss << "Recved img encoding: "
     << std::string(reinterpret_cast<const char *>(msg->encoding.data()))
     << ", h: " << msg->height << ", w: " << msg->width
     << ", step: " << msg->step << ", index: " << msg->index
     << ", stamp: " << msg->time_stamp.sec << "_"
     << msg->time_stamp.nanosec << ", data size: " << msg->data_size;
  RCLCPP_DEBUG(rclcpp::get_logger("LineFollowerPerceptionNode"), "%s", ss.str().c_str());

  auto model_manage = GetModel();
  if (!model_manage)
  {
    RCLCPP_ERROR(rclcpp::get_logger("LineFollowerPerceptionNode"), "Invalid model");
    return;
  }

  hbDNNRoi roi;
  roi.left = roi_left_;
  roi.top = roi_top_;
  roi.right = roi_right_;
  roi.bottom = roi_bottom_;

  cv::Mat img_mat(msg->height * 3 / 2, msg->width, CV_8UC1, (void *)(msg->data.data()));
  cv::Range rowRange(roi.top, roi.bottom);
  cv::Range colRange(roi.left, roi.right);
  cv::Mat crop_img_mat = hobot_cv::hobotcv_crop(img_mat, msg->height, msg->width, input_width_, input_height_, rowRange, colRange);

  std::shared_ptr<hobot::dnn_node::NV12PyramidInput> pyramid = nullptr;
  pyramid = hobot::dnn_node::ImageProc::GetNV12PyramidFromNV12Img(
      reinterpret_cast<const char *>(crop_img_mat.data),
      input_width_,
      input_height_,
      input_width_,
      input_height_);
  if (!pyramid)
  {
    RCLCPP_ERROR(rclcpp::get_logger("LineFollowerPerceptionNode"), "Get Nv12 pym fail!");
    return;
  }
  std::vector<std::shared_ptr<DNNInput>> inputs;
  auto rois = std::make_shared<std::vector<hbDNNRoi>>();
  roi.left = 0;
  roi.top = 0;
  roi.right = input_width_;
  roi.bottom = input_height_;
  rois->push_back(roi);

  for (size_t i = 0; i < rois->size(); i++)
  {
    for (int32_t j = 0; j < model_manage->GetInputCount(); j++)
    {
      inputs.push_back(pyramid);
    }
  }

  auto dnn_output = std::shared_ptr<DnnNodeOutput>();

  Predict(inputs, dnn_output, rois);
}

int LineFollowerPerceptionNode::Predict(
    std::vector<std::shared_ptr<DNNInput>> &dnn_inputs,
    const std::shared_ptr<DnnNodeOutput> &output,
    const std::shared_ptr<std::vector<hbDNNRoi>> rois)
{
  // RCLCPP_INFO(rclcpp::get_logger("LineFollowerPerceptionNode"), "input size:%ld roi size:%ld", dnn_inputs.size(), rois->size());
  return Run(dnn_inputs,
             output,
             rois,
             true);
}

int32_t LineCoordinateParser::Parse(
    std::shared_ptr<LineCoordinateResult> &output,
    std::shared_ptr<DNNTensor> &output_tensor)
{
  if (!output_tensor)
  {
    RCLCPP_ERROR(rclcpp::get_logger("LineFollowerPerceptionNode"), "invalid out tensor");
    rclcpp::shutdown();
  }
  std::shared_ptr<LineCoordinateResult> result;
  if (!output)
  {
    result = std::make_shared<LineCoordinateResult>();
    output = result;
  }
  else
  {
    result = std::dynamic_pointer_cast<LineCoordinateResult>(output);
  }
  DNNTensor &tensor = *output_tensor;
  const int32_t *shape = tensor.properties.validShape.dimensionSize;
  RCLCPP_DEBUG(rclcpp::get_logger("LineFollowerPerceptionNode"),
               "PostProcess shape[1]: %d shape[2]: %d shape[3]: %d",
               shape[1],
               shape[2],
               shape[3]);
  hbSysFlushMem(&(tensor.sysMem[0]), HB_SYS_MEM_CACHE_INVALIDATE);
  float x = reinterpret_cast<float *>(tensor.sysMem[0].virAddr)[0];
  float y = reinterpret_cast<float *>(tensor.sysMem[0].virAddr)[1];
  result->x = (x * 112 + 112) * 640.0 / 224.0;
  result->y = 224 - (y * 112 + 112) + 240;
  // RCLCPP_INFO(rclcpp::get_logger("LineFollowerPerceptionNode"),
  //             "coor rawx: %f,  rawy:%f, x: %f    y:%f", x, y, result->x, result->y);
  return 0;
}

int main(int argc, char *argv[])
{

  rclcpp::init(argc, argv);
  RCLCPP_INFO(rclcpp::get_logger("LineFollowerPerceptionNode"), "Pkg start.");
  rclcpp::spin(std::make_shared<LineFollowerPerceptionNode>("GetLineCoordinate"));

  rclcpp::shutdown();

  RCLCPP_WARN(rclcpp::get_logger("LineFollowerPerceptionNode"), "Pkg exit.");
  return 0;
}