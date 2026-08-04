#include "ParseModel.hpp"






int calculate_product(const std::vector<int64_t>& shape) {
	size_t num_elements = 1;
	for (auto& i : shape) {
		num_elements = num_elements * i;
	}
	return num_elements;
}


std::string print_shape(const std::vector<int64_t>& shape) {
	std::stringstream ss("");
	for (size_t i = 0; i < shape.size() - 1; i++) {
		ss << shape[i] << "x";
	}
	ss << shape[shape.size() - 1];
	return ss.str();
}


void GetInOutInfo(InOutInfo& input_info, InOutInfo& output_info, Ort::Session& session, Ort::AllocatorWithDefaultOptions& allocator) {
	//Get Input Info
	input_info.num_nodes = session.GetInputCount();
	std::cout << "Input Node Name/Shape (" << input_info.num_nodes << "):" << std::endl;

	for (size_t i = 0; i < input_info.num_nodes; i++) {
		//Get input name
		auto input_name = session.GetInputNameAllocated(i, allocator);
		input_info.nodes_name.push_back(std::string(input_name.get()));

		//Get input shape
		Ort::TypeInfo input_type_info = session.GetInputTypeInfo(i);
		auto input_tensor_info = input_type_info.GetTensorTypeAndShapeInfo();
		std::vector<int64_t> input_dims = input_tensor_info.GetShape();
		input_info.nodes_shape.push_back(input_dims);
        ONNXTensorElementDataType input_elements_type = input_tensor_info.GetElementType();
        input_info.elements_type.push_back(input_elements_type);

		std::cout << "\t" << input_info.nodes_name[i] << " : " << print_shape(input_info.nodes_shape[i]) << std::endl;

	}

	//Get Output Info
	//Get Input Info
	output_info.num_nodes = session.GetOutputCount();
	std::cout << "Output Node Name/Shape (" << output_info.num_nodes << "):" << std::endl;

	for (size_t i = 0; i < output_info.num_nodes; i++) {
		//Get output name
		auto output_name = session.GetOutputNameAllocated(i, allocator);
		output_info.nodes_name.push_back(std::string(output_name.get()));

		//Get input shape
		Ort::TypeInfo output_type_info = session.GetOutputTypeInfo(i);
		auto output_tensor_info = output_type_info.GetTensorTypeAndShapeInfo();
		std::vector<int64_t> output_dims = output_tensor_info.GetShape();
		output_info.nodes_shape.push_back(output_dims);

		std::cout << "\t" << output_info.nodes_name[i] << " : " << print_shape(output_info.nodes_shape[i]) << std::endl;
	}

}





/* Simple IEEE 754 half-precision (float16) conversion utility in C/C++. Can be replaced with half.hpp or other FP16
 * libraries if available. */
uint16_t Float32ToFloat16(float value)
{
    uint32_t asInt;
    memcpy(&asInt, &value, sizeof(value));

    uint32_t sign = (asInt >> 16) & 0x8000;
    uint32_t exponent = ((asInt >> 23) & 0xFF) - 127 + 15;
    uint32_t mantissa = asInt & 0x007FFFFF;

    if (exponent <= 0)
    {
        return static_cast<uint16_t>(sign);
    }
    else if (exponent >= 31)
    {
        return static_cast<uint16_t>(sign | 0x7C00); // INF
    }

    uint16_t half = static_cast<uint16_t>(sign | (exponent << 10) | (mantissa >> 13));
    return half;
}

std::vector<uint16_t> ConvertFloat32ToFloat16(const std::vector<float>& float32Data)
{
    std::vector<uint16_t> float16Data(float32Data.size());
    for (size_t i = 0; i < float32Data.size(); ++i)
    {
        float16Data[i] = Float32ToFloat16(float32Data[i]);
    }
    return float16Data;
}

float Float16ToFloat32(uint16_t value)
{
    uint32_t sign = (value >> 15) & 0x1;
    uint32_t exponent = (value >> 10) & 0x1F;
    uint32_t mantissa = value & 0x3FF;

    if (exponent == 0)
    {
        return static_cast<float>((sign ? -1 : 1) * 0.0f);
    }
    else if (exponent == 31)
    {
        return (sign ? -1 : 1) * (mantissa == 0 ? std::numeric_limits<float>::infinity() : std::nanf(""));
    }

    exponent = exponent + (127 - 15); // Bias correction
    mantissa = mantissa << 13;        // Shift mantissa to float position

    uint32_t result = (sign << 31) | (exponent << 23) | mantissa;
    return *reinterpret_cast<float*>(&result);
}

std::vector<float> ConvertFloat16ToFloat32(const std::vector<uint16_t>& float16Data)
{
    std::vector<float> float32Data(float16Data.size());
    for (size_t i = 0; i < float16Data.size(); ++i)
    {
        float32Data[i] = Float16ToFloat32(float16Data[i]);
    }
    return float32Data;
}