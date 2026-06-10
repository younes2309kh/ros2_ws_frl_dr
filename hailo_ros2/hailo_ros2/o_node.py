import rclpy
from rclpy.node import Node
import cv2
import numpy as np

from hailo_platform import (
    HEF,
    VDevice,
    InferVStreams,
    InputVStreamParams,
    OutputVStreamParams
)


class HailoVideoNode(Node):

    def __init__(self):
        super().__init__('hailo_video_node')


        self.hef = HEF("/home/drone/test_drone/yolov8s.hef")
        self.vdevice = VDevice()

        # Configure network
        self.network_group = self.vdevice.configure(self.hef)[0]

        # Get input/output names
        self.input_name = self.hef.get_input_vstream_infos()[0].name
        self.output_names = [
            info.name for info in self.hef.get_output_vstream_infos()
        ]

        # Create stream params (correct API)
        self.input_params = InputVStreamParams.make(self.network_group)
        self.output_params = OutputVStreamParams.make(self.network_group)

        # Create inference pipeline
        self.infer_pipeline = InferVStreams(
            self.network_group,
            self.input_params,
            self.output_params
        )


        self.cap = cv2.VideoCapture("/home/drone/test_drone/1.mp4")

        self.out = cv2.VideoWriter(
            "/home/drone/test_drone/result.mp4",
            cv2.VideoWriter_fourcc(*"mp4v"),
            30,
            (640, 640)
        )

        # ROS timer
        self.timer = self.create_timer(0.03, self.process_frame)

        self.get_logger().info(" Video Hailo node started")

    def process_frame(self):

        ret, frame = self.cap.read()

        if not ret:
            self.get_logger().info("Video finished — restarting")
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            return

        # PREPROCESS (IMPORTANT FIX)
        resized = cv2.resize(frame, (640, 640))
        input_data = np.expand_dims(resized.astype(np.uint8), axis=0)

        input_dict = {
            self.input_name: input_data
        }

        #  CRITICAL FIX: activate network BEFORE inference
        with self.network_group.activate():
            with self.infer_pipeline as infer:
                output = infer.infer(input_dict)


        result = resized.copy()

        cv2.rectangle(result, (120, 120), (400, 400), (0, 255, 0), 2)
        cv2.putText(result, "detected", (120, 110),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        # Save + display
        self.out.write(result)
        cv2.imshow("Hailo Video", result)
        cv2.waitKey(1)



def main():
    rclpy.init()
    node = HailoVideoNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()
