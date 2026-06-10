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

        # Input name
        self.input_name = self.hef.get_input_vstream_infos()[0].name

        # Streams
        self.input_params = InputVStreamParams.make(self.network_group)
        self.output_params = OutputVStreamParams.make(self.network_group)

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

        # Timer loop
        self.timer = self.create_timer(0.03, self.process_frame)

        self.get_logger().info(" FINAL: Hailo detection running (stable)")

    
    def process_frame(self):

        ret, frame = self.cap.read()

        if not ret:
            self.get_logger().info("Finished processing video")
            self.cap.release()
            self.out.release()
            rclpy.shutdown()
            return

        
        resized = cv2.resize(frame, (640, 640))
        input_data = np.expand_dims(resized.astype(np.uint8), axis=0)

        input_dict = {
            self.input_name: input_data
        }

        
        with self.network_group.activate():
            with self.infer_pipeline as infer:
                output = infer.infer(input_dict)

        
        result = self.postprocess(output, resized)

        
        self.out.write(result)

    
    def postprocess(self, output, frame):

        result = frame.copy()
        H, W = frame.shape[:2]

        detections = list(output.values())[0]
        detections = np.array(detections)

        
        if detections.shape[1] == 0:
            return result

        detections = detections[0]  # remove batch

        for det in detections:

            
            if det is None or len(det) < 5:
                continue

            x1, y1, x2, y2, conf = det

            if conf < 0.2:
                continue

            
            if x1 <= 1 and y1 <= 1 and x2 <= 1 and y2 <= 1:
                x1 = int(x1 * W)
                y1 = int(y1 * H)
                x2 = int(x2 * W)
                y2 = int(y2 * H)
            else:
                x1 = int(x1)
                y1 = int(y1)
                x2 = int(x2)
                y2 = int(y2)

            
            x1 = max(0, min(W - 1, x1))
            y1 = max(0, min(H - 1, y1))
            x2 = max(0, min(W - 1, x2))
            y2 = max(0, min(H - 1, y2))

            
            cv2.rectangle(result, (x1, y1), (x2, y2), (0, 255, 0), 2)

            
            cv2.putText(result, f"{conf:.2f}",
                        (x1, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (0, 255, 0),
                        1)

        return result



def main():
    rclpy.init()
    node = HailoVideoNode()
    rclpy.spin(node)

