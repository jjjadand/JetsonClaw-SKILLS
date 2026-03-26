import numpy as np
import tensorrt as trt
import pycuda.driver as cuda
import pycuda.autoinit  # noqa: F401

TRT_LOGGER = trt.Logger(trt.Logger.WARNING)


class TRTEngine:
    """TensorRT 推理封装，适配 JetPack 6.2 / TRT 10.x"""

    def __init__(self, engine_path: str):
        with open(engine_path, "rb") as f, trt.Runtime(TRT_LOGGER) as runtime:
            self.engine = runtime.deserialize_cuda_engine(f.read())
        self.context = self.engine.create_execution_context()
        self.stream = cuda.Stream()

        self.inputs = {}
        self.outputs = {}

        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            shape = tuple(self.engine.get_tensor_shape(name))
            dtype = trt.nptype(self.engine.get_tensor_dtype(name))
            host = cuda.pagelocked_empty(int(np.prod(shape)), dtype)
            device = cuda.mem_alloc(host.nbytes)
            self.context.set_tensor_address(name, int(device))
            info = {"host": host, "device": device, "shape": shape, "dtype": dtype}
            if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                self.inputs[name] = info
            else:
                self.outputs[name] = info

        first_input = next(iter(self.inputs.values()))
        _, _, self.input_h, self.input_w = first_input["shape"]
        self.input_name = next(iter(self.inputs))

    def infer(self, img_chw: np.ndarray) -> dict:
        inp = self.inputs[self.input_name]
        np.copyto(inp["host"], img_chw.ravel())
        cuda.memcpy_htod_async(inp["device"], inp["host"], self.stream)
        self.context.execute_async_v3(stream_handle=self.stream.handle)
        for info in self.outputs.values():
            cuda.memcpy_dtoh_async(info["host"], info["device"], self.stream)
        self.stream.synchronize()
        return {
            name: info["host"].reshape(info["shape"]).copy()
            for name, info in self.outputs.items()
        }
