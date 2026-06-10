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

        self.network_group = self.vdevice.configure(self.hef)[0]

        # Input/Output info
        self.input_name = self.hef.get_input_vstream_infos()[0].name
        
        output_infos = self.hef.get_output_vstream_infos()
        self.get_logger().info(f"Output layers: {[info.name for info in output_infos]}")

        # Streams
        self.input_params = InputVStreamParams.make(self.network_group)
        self.output_params = OutputVStreamParams.make(self.network_group)

        self.infer_pipeline = InferVStreams(
            self.network_group,
            self.input_params,
            self.output_params
        )


        self.cap = cv2.VideoCapture("/home/drone/test_drone/3.mp4")

        self.out = cv2.VideoWriter(
            "/home/drone/test_drone/new_model_results.mp4",
            cv2.VideoWriter_fourcc(*"mp4v"),
            30,
            (640, 640)
        )

        self.timer = self.create_timer(0.03, self.process_frame)

        self.frame_count = 0
        self.total_detections = 0
        self.get_logger().info(" Hailo detection node started (UINT8 input)")

    # -------------------------
    def process_frame(self):

        ret, frame = self.cap.read()

        if not ret:
            self.get_logger().info(f" Finished. Total detections: {self.total_detections}")
            self.cap.release()
            self.out.release()
            rclpy.shutdown()
            return

        self.frame_count += 1

        # CORRECT preprocessing for Hailo YOLOv8
        resized = cv2.resize(frame, (640, 640))
        # Keep BGR format (OpenCV default) and UINT8
        input_data = np.expand_dims(resized.astype(np.uint8), axis=0)

        input_dict = {
            self.input_name: input_data
        }

        # Inference
        with self.network_group.activate():
            with self.infer_pipeline as infer:
                output = infer.infer(input_dict)

        # Debug output
        if self.frame_count % 30 == 1:
            for name, out in output.items():
                out_array = np.array(out)
                self.get_logger().info(f"Output '{name}': shape {out_array.shape}")
                
                if out_array.size > 0:
                    self.get_logger().info(f"  min={out_array.min():.3f}, max={out_array.max():.3f}")
                else:
                    self.get_logger().info(f"  EMPTY (no detections)")

        # Postprocess
        result = self.postprocess(output, resized)

        # Save
        self.out.write(result)

    # -------------------------
    def postprocess(self, output, frame):

        result = frame.copy()
        H, W = frame.shape[:2]

        # Get NMS output
        output_name = 'yolov8s/yolov8_nms_postprocess'
        detections = output.get(output_name, list(output.values())[0])
        detections = np.array(detections)

        if self.frame_count % 30 == 1:
            self.get_logger().info(f"Detection shape: {detections.shape}")

        # Handle the (1, 1, 0, 5) shape - squeeze extra dimensions
        while len(detections.shape) > 2:
            detections = detections[0]

        # Now shape should be (num_detections, 5)
        if detections.size == 0 or detections.shape[0] == 0:
            if self.frame_count % 30 == 1:
                self.get_logger().info("No detections after squeezing")
            return result

        detection_count = 0

        for det in detections:

            if len(det) < 5:
                continue

            # YOLOv8 NMS output: [x1, y1, x2, y2, conf, class_id]
            x1, y1, x2, y2, conf = det[:5]

            # Lower threshold
            if conf < 0.10:
                continue

            detection_count += 1
            self.total_detections += 1

            # Check coordinate format
            if max(x1, y1, x2, y2) <= 1.0:
                # Normalized
                x1 = int(x1 * W)
                y1 = int(y1 * H)
                x2 = int(x2 * W)
                y2 = int(y2 * H)
            else:
                # Pixels
                x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)

            # Clamp
            x1 = max(0, min(W - 1, x1))
            y1 = max(0, min(H - 1, y1))
            x2 = max(0, min(W - 1, x2))
            y2 = max(0, min(H - 1, y2))

            if x2 <= x1 or y2 <= y1:
                continue

            # Draw box
            cv2.rectangle(result, (x1, y1), (x2, y2), (0, 255, 0), 3)

            # Label
            label = f"{conf:.2f}"
            cv2.putText(result, label,
                        (x1, max(y1 - 10, 10)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 255, 0),
                        2)

        if detection_count > 0 or self.frame_count % 30 == 1:
            self.get_logger().info(f"Frame {self.frame_count}: {detection_count} detections")

        return result


def main():
    rclpy.init()
    node = HailoVideoNode()
    rclpy.spin(node)


if __name__ == '__main__':
    main()
