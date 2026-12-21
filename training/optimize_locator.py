"""Lower non-overlapping INT8 transpose convolutions to Conv2D + DepthToSpace."""
import argparse
from copy import deepcopy
from pathlib import Path

import flatbuffers
import numpy as np
from tensorflow.lite.python import schema_py_generated as schema


def add_tensor(graph, tensor):
    graph.tensors.append(tensor)
    return len(graph.tensors) - 1


def operator(opcode, inputs, outputs, options_type, options):
    op = schema.OperatorT()
    op.opcodeIndex = opcode
    op.inputs = inputs
    op.outputs = outputs
    op.builtinOptionsType = options_type
    op.builtinOptions = options
    return op


def lower(model):
    if len(model.subgraphs) != 1:
        raise ValueError("Expected a single-subgraph locator")
    graph = model.subgraphs[0]
    codes = schema.BuiltinOperator
    conv = next(i for i, code in enumerate(model.operatorCodes) if code.builtinCode == codes.CONV_2D)
    shuffle = schema.OperatorCodeT()
    shuffle.builtinCode = shuffle.deprecatedBuiltinCode = codes.DEPTH_TO_SPACE
    model.operatorCodes.append(shuffle)
    depth_to_space = len(model.operatorCodes) - 1
    ops = []
    replaced = 0
    for op in graph.operators:
        if model.operatorCodes[op.opcodeIndex].builtinCode != codes.TRANSPOSE_CONV:
            ops.append(op)
            continue

        options = op.builtinOptions
        if (len(op.inputs) != 3 or len(op.outputs) != 1
                or options.strideH != 2 or options.strideW != 2
                or options.padding != schema.Padding.SAME
                or options.fusedActivationFunction != schema.ActivationFunctionType.NONE):
            raise ValueError("Expected a stride-2 transpose convolution without bias or activation")
        _, weight_id, input_id = map(int, op.inputs)
        output_id = int(op.outputs[0])
        weights, source, target = (graph.tensors[i] for i in (weight_id, input_id, output_id))
        channels, kh, kw, input_channels = map(int, weights.shape)
        batch, height, width, depth = map(int, source.shape)
        weight_quant = weights.quantization
        if ((kh, kw, depth) != (2, 2, input_channels)
                or tuple(target.shape) != (batch, 2 * height, 2 * width, channels)
                or any(t.type != schema.TensorType.INT8 for t in (source, weights, target))
                or weight_quant.quantizedDimension != 0
                or len(weight_quant.scale) != channels or any(weight_quant.zeroPoint)
                or sum(weight_id in other.inputs for other in graph.operators) != 1
                or sum(t.buffer == weights.buffer for t in graph.tensors) != 1):
            raise ValueError("Unexpected transpose convolution tensors or quantization")

        # Each input pixel contributes to four distinct output positions.
        # Pack the four sets of filters as output channels in spatial order.
        buffer = model.buffers[weights.buffer]
        buffer.data = buffer.data.reshape(channels, 2, 2, depth).transpose(1, 2, 0, 3).flatten()
        weights.shape = [4 * channels, 1, 1, depth]
        weight_quant.scale = np.tile(weight_quant.scale, 4)
        weight_quant.zeroPoint = np.tile(weight_quant.zeroPoint, 4)

        bias_buffer = schema.BufferT()
        bias_buffer.data = np.zeros(4 * channels, dtype="<i4").view(np.uint8)
        model.buffers.append(bias_buffer)
        bias = schema.TensorT()
        bias.name = b"upsample_zero_bias"
        bias.buffer = len(model.buffers) - 1
        bias.shape = [4 * channels]
        bias.type = schema.TensorType.INT32
        bias.quantization = deepcopy(weight_quant)
        bias.quantization.scale = weight_quant.scale * source.quantization.scale[0]
        bias_id = add_tensor(graph, bias)

        packed = deepcopy(target)
        packed.name = target.name + b"/packed"
        packed.shape = [batch, height, width, 4 * channels]
        packed.buffer = 0
        packed_id = add_tensor(graph, packed)
        conv_options = schema.Conv2DOptionsT()
        conv_options.padding = schema.Padding.VALID
        conv_options.strideH = conv_options.strideW = 1
        shuffle_options = schema.DepthToSpaceOptionsT()
        shuffle_options.blockSize = 2
        ops.extend((
            operator(conv, [input_id, weight_id, bias_id], [packed_id],
                     schema.BuiltinOptions.Conv2DOptions, conv_options),
            operator(depth_to_space, [packed_id], [output_id],
                     schema.BuiltinOptions.DepthToSpaceOptions, shuffle_options),
        ))
        replaced += 1
    if replaced != 2:
        raise ValueError(f"Expected two transpose convolutions, found {replaced}")
    graph.operators = ops


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.source.resolve() == args.output.resolve():
        parser.error("Use a separate output file")
    model = schema.ModelT.InitFromObj(schema.Model.GetRootAsModel(args.source.read_bytes()))
    lower(model)
    builder = flatbuffers.Builder(0)
    builder.Finish(model.Pack(builder), file_identifier=b"TFL3")
    args.output.write_bytes(builder.Output())


if __name__ == "__main__":
    main()
