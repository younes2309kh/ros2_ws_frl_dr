import rclpy
from rclpy.node import Node
import cv2
import numpy as np

from hailo_platform import (
    HEF,
    VDevice,
    InferVStreams,
    InputVStreamParams,
    OutputVStreamParams,
)



CLASS_NAMES = ['nid']  


CONF_THRESHOLD = 0.45


def letterbox(img, new_shape=(640, 640), color=(114, 114, 114)):
    """Resize en gardant le ratio + padding (comme YOLOv8 officiel)."""
    h, w = img.shape[:2]
    r = min(new_shape[0] / h, new_shape[1] / w)
    new_unpad = (int(round(w * r)), int(round(h * r)))
    dw = new_shape[1] - new_unpad[0]
    dh = new_shape[0] - new_unpad[1]
    dw /= 2
    dh /= 2
    img_resized = cv2.resize(img, new_unpad, interpolation=cv2.INTER_LINEAR)
    top = int(round(dh - 0.1))
    bottom = int(round(dh + 0.1))
    left = int(round(dw - 0.1))
    right = int(round(dw + 0.1))
    img_padded = cv2.copyMakeBorder(
        img_resized, top, bottom, left, right,
        cv2.BORDER_CONSTANT, value=color
    )
    return img_padded, r, (left, top)


class HailoVideoNode(Node):

    def __init__(self):
        super().__init__('hailo_video_node')


        self.hef = HEF("/home/drone/ros2_ws/src/hailo_ros2/model/model.hef")
        self.vdevice = VDevice()
        self.network_group = self.vdevice.configure(self.hef)[0]

        self.input_name = self.hef.get_input_vstream_infos()[0].name
        output_infos = self.hef.get_output_vstream_infos()
        self.output_name = output_infos[0].name
        self.get_logger().info(f"Input: {self.input_name}")
        self.get_logger().info(f"Output layers: {[info.name for info in output_infos]}")

        self.input_params = InputVStreamParams.make(self.network_group)
        self.output_params = OutputVStreamParams.make(self.network_group)

        self.infer_pipeline = InferVStreams(
            self.network_group,
            self.input_params,
            self.output_params
        )

        # Active le network group UNE SEULE FOIS
        self.activation = self.network_group.activate()
        self.activation.__enter__()


        self.cap = cv2.VideoCapture("/home/drone/test_drone/test.mp4")

        self.out = cv2.VideoWriter(
            "/home/drone/test_drone/test_results_2.mp4",
            cv2.VideoWriter_fourcc(*"mp4v"),
            30,
            (640, 640)
        )

        self.timer = self.create_timer(0.03, self.process_frame)
        self.frame_count = 0
        self.total_detections = 0
        self.get_logger().info(f"Hailo detection node started ({len(CLASS_NAMES)} class)")


    def process_frame(self):

        ret, frame = self.cap.read()

        if not ret:
            self.get_logger().info(f"Finished. Total detections: {self.total_detections}")
            self.cap.release()
            self.out.release()
            try:
                self.activation.__exit__(None, None, None)
            except Exception:
                pass
            rclpy.shutdown()
            return

        self.frame_count += 1



        img_letterbox, ratio, (pad_x, pad_y) = letterbox(frame, (640, 640))
        # 2. BGR -> RGB
        img_rgb = cv2.cvtColor(img_letterbox, cv2.COLOR_BGR2RGB)
        # 3. UINT8 (modèle quantifié)
        input_data = np.expand_dims(img_rgb.astype(np.uint8), axis=0)

        input_dict = {self.input_name: input_data}

        # Inference
        with self.infer_pipeline as infer:
            output = infer.infer(input_dict)

        if self.frame_count == 1:
            for name, out_val in output.items():
                self.get_logger().info(f"=== Output '{name}' ===")
                self.get_logger().info(f"  type: {type(out_val)}")
                if isinstance(out_val, list):
                    self.get_logger().info(f"  list length: {len(out_val)}")
                    if len(out_val) > 0:
                        elem = out_val[0]
                        self.get_logger().info(f"  [0] type: {type(elem)}")
                        if isinstance(elem, list):
                            self.get_logger().info(f"  [0] length (num classes): {len(elem)}")
                            for i, c in enumerate(elem):
                                arr = np.array(c)
                                if arr.size > 0:
                                    self.get_logger().info(f"    class {i}: shape={arr.shape}, sample={arr[0] if arr.shape[0]>0 else 'empty'}")
                        else:
                            arr = np.array(elem)
                            self.get_logger().info(f"  [0] shape: {arr.shape}")
                else:
                    arr = np.array(out_val)
                    self.get_logger().info(f"  shape: {arr.shape}")

        # Postprocess
        result = self.postprocess(output, img_letterbox)

        self.out.write(result)


    def postprocess(self, output, display_img):
        """
        Sortie NMS Hailo YOLOv8 (1 classe) :
          output[layer_name] = list batch (len=1)
          output[layer_name][0] = list classes (len=1 pour 1 classe)
          output[layer_name][0][0] = np.array shape (N, 5) : [y1, x1, y2, x2, score]
                                     coordonnées normalisées 0-1
        """
        result = display_img.copy()
        H, W = display_img.shape[:2]

        nms_output = output.get(self.output_name, list(output.values())[0])

        # Naviguer dans la structure imbriquée
        batch_results = None
        if isinstance(nms_output, list):
            if len(nms_output) > 0:
                batch_results = nms_output[0]
        else:
            arr = np.array(nms_output)
            while len(arr.shape) > 2:
                arr = arr[0]
            batch_results = [arr]

        if batch_results is None:
            return result

        # batch_results doit être itérable (une entrée par classe)
        if not isinstance(batch_results, (list, tuple)):
            batch_results = [batch_results]

        detection_count = 0

        for class_id, class_dets in enumerate(batch_results):
            class_dets = np.array(class_dets)

            if class_dets.size == 0 or class_dets.shape[0] == 0:
                continue

            # Au cas où il manque une dimension
            if len(class_dets.shape) == 1:
                class_dets = class_dets.reshape(1, -1)

            for det in class_dets:
                if len(det) < 5:
                    continue

                # Ordre Hailo NMS : [y1, x1, y2, x2, score]
                y1, x1, y2, x2, score = det[:5]

                if score < CONF_THRESHOLD:
                    continue

                # Coords normalisées -> pixels
                x1_p = int(x1 * W)
                y1_p = int(y1 * H)
                x2_p = int(x2 * W)
                y2_p = int(y2 * H)

                # Clamp
                x1_p = max(0, min(W - 1, x1_p))
                y1_p = max(0, min(H - 1, y1_p))
                x2_p = max(0, min(W - 1, x2_p))
                y2_p = max(0, min(H - 1, y2_p))

                if x2_p <= x1_p or y2_p <= y1_p:
                    continue

                detection_count += 1
                self.total_detections += 1

                label_name = CLASS_NAMES[class_id] if class_id < len(CLASS_NAMES) else f"id{class_id}"
                label = f"{label_name}"

                cv2.rectangle(result, (x1_p, y1_p), (x2_p, y2_p), (0, 255, 0), 2)
                cv2.putText(result, label, (x1_p, max(y1_p - 8, 12)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        if detection_count > 0 or self.frame_count % 30 == 1:
            self.get_logger().info(f"Frame {self.frame_count}: {detection_count} detections")

        return result


def main():
    rclpy.init()
    node = HailoVideoNode()
    rclpy.spin(node)


if __name__ == '__main__':
    main()