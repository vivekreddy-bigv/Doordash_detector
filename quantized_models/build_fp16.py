"""FP16 TensorRT engines with the TensorRT 11 API (Ultralytics 8.4.43's own engine export uses calls TensorRT 11 removed).
TensorRT 11 networks are strongly typed: the engine runs in the precision stored in the ONNX file, so the ONNX is
exported in FP16. The engine gets Ultralytics' metadata header, so YOLO()/AutoBackend can load it as usual."""
import ast, json, sys, time
import onnx, tensorrt as trt
from ultralytics import YOLO

for pt in sys.argv[1:]:
    t = time.time()
    onnx_path = YOLO(pt).export(format="onnx", half=True, device=0, imgsz=640, batch=1, end2end=True, max_det=500, simplify=True)
    meta = {}
    for p in onnx.load(onnx_path, load_external_data=False).metadata_props:
        try:
            meta[p.key] = ast.literal_eval(p.value)
        except Exception:
            meta[p.key] = p.value
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    net = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    parser = trt.OnnxParser(net, logger)
    if not parser.parse_from_file(onnx_path):
        raise SystemExit("\n".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
    for i in range(net.num_inputs):
        print("input", net.get_input(i).name, net.get_input(i).shape, net.get_input(i).dtype)
    for i in range(net.num_outputs):
        print("output", net.get_output(i).name, net.get_output(i).shape, net.get_output(i).dtype)
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 << 30)
    plan = builder.build_serialized_network(net, config)
    engine_path = onnx_path.replace(".onnx", ".engine")
    with open(engine_path, "wb") as f:
        m = json.dumps(meta).encode()
        f.write(len(m).to_bytes(4, byteorder="little", signed=True))
        f.write(m)
        f.write(plan)
    print(f"BUILT {engine_path} in {time.time() - t:.0f}s, metadata: { {k: meta[k] for k in ('end2end', 'imgsz', 'half') if k in meta} }", flush=True)
