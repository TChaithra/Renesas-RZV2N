# Board staging layout

After model conversion and application compilation, this directory must contain:

```text
anpr_v2n
vehicle_yolo_onnx/deploy.{json,params,so}
plate_yolo_onnx/deploy.{json,params,so}
cct_cpu_tvm/deploy.{json,params,so}
lists/whitelist.txt
lists/blacklist.txt
```

Run `anpr_v2n` from this directory so its default relative model paths resolve.
