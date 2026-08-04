#include<onnxruntime_cxx_api.h>
#include<iostream>
#include<sstream>

struct InOutInfo {
	size_t num_nodes;
	std::vector<std::string> nodes_name;
	std::vector<std::vector<int64_t>> nodes_shape;
	std::vector<ONNXTensorElementDataType> elements_type;
};


int calculate_product(const std::vector<int64_t>& shape);

std::string print_shape(const std::vector<int64_t>& shape);

void GetInOutInfo(InOutInfo& input_info, InOutInfo& output_info, Ort::Session& session, Ort::AllocatorWithDefaultOptions& allocator);

std::vector<uint16_t> ConvertFloat32ToFloat16(const std::vector<float>& float32Data);

std::vector<float> ConvertFloat16ToFloat32(const std::vector<uint16_t>& float16Data);