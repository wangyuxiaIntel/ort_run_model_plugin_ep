#include<algorithm>
#include<iostream>
#include<time.h>
#include<string>
#include<cstdlib>
#include<chrono>
#include<sstream>
#include<vector>
#include<optional>
#include<onnxruntime_cxx_api.h>
#include "ParseModel.hpp"


struct CommandLineOptions {
#ifdef _WIN32
	std::basic_string<ORTCHAR_T> model_path;
#else
	std::string model_path;
#endif
	int duration = 10;
	// Raw value passed to -d. Either a single device ("NPU") or, for a ".AUTO" EP,
	// an ordered priority list ("AUTO:NPU,CPU").
	std::string device_arg = "CPU";
	// Resolved, ordered device list. The first entry has the highest priority.
	std::vector<std::string> devices;
	std::string config_dir = "";
	// EP name to match against OrtEpDevice::EpName().
	std::string ep_name = "OpenVINOExecutionProvider";
	// Registration name for the plugin EP library. Must not collide with a built-in EP name.
	std::string ep_registration_name = "ov_plugin_ep";
	// Path of the plugin EP shared library to register.
#ifdef _WIN32
	std::basic_string<ORTCHAR_T> ep_lib_path = ORT_TSTR("onnxruntime_providers_openvino.dll");
#else
	std::string ep_lib_path = "libonnxruntime_providers_openvino.so";
#endif
};

// Convert an OrtHardwareDeviceType to the OpenVINO style device string.
static std::string HardwareDeviceTypeToString(OrtHardwareDeviceType type) {
	switch (type) {
	case OrtHardwareDeviceType_CPU: return "CPU";
	case OrtHardwareDeviceType_GPU: return "GPU";
	case OrtHardwareDeviceType_NPU: return "NPU";
	default: return "UNKNOWN";
	}
}

// The ".AUTO" suffix identifies an OpenVINO meta-device EP, e.g.
// "OpenVINOExecutionProvider.AUTO". Such an EP accepts an ordered list of devices.
static const char kAutoEpSuffix[] = ".AUTO";
static const char kAutoDevicePrefix[] = "AUTO:";

static bool IsAutoEp(const std::string& ep_name) {
	const size_t suffix_len = sizeof(kAutoEpSuffix) - 1;
	return ep_name.size() > suffix_len &&
		ep_name.compare(ep_name.size() - suffix_len, suffix_len, kAutoEpSuffix) == 0;
}

// Built-in EPs are always present in Env::GetEpDevices() and must not be registered as a library.
static bool IsBuiltInEp(const std::string& ep_name) {
	return ep_name == "CPUExecutionProvider";
}

// Trim surrounding whitespace.
static std::string Trim(const std::string& value) {
	const auto b = value.find_first_not_of(" \t");
	if (b == std::string::npos) return {};
	const auto e = value.find_last_not_of(" \t");
	return value.substr(b, e - b + 1);
}

// Split a comma separated string, e.g. "NPU,CPU" -> {"NPU", "CPU"}.
static std::vector<std::string> SplitCsv(const std::string& value) {
	std::vector<std::string> parts;
	std::stringstream ss(value);
	std::string item;
	while (std::getline(ss, item, ',')) {
		std::string trimmed = Trim(item);
		if (!trimmed.empty()) parts.push_back(trimmed);
	}
	return parts;
}

// Validate the -d value against the selected EP and produce the ordered device list.
//   ".AUTO" EP  -> requires "AUTO:<D1>[,<D2>...]" (priority order, highest first)
//   other EPs   -> requires exactly one device, e.g. "NPU"
static bool ResolveDevices(CommandLineOptions& args) {
	const std::string value = Trim(args.device_arg);
	const size_t prefix_len = sizeof(kAutoDevicePrefix) - 1;
	const bool has_auto_prefix = value.size() > prefix_len &&
		value.compare(0, prefix_len, kAutoDevicePrefix) == 0;

	if (IsAutoEp(args.ep_name)) {
		if (!has_auto_prefix) {
			std::cerr << "Error: EP '" << args.ep_name << "' requires -d in the form "
				"AUTO:<DEV1>,<DEV2>, e.g. -d AUTO:NPU,CPU" << std::endl;
			return false;
		}
		args.devices = SplitCsv(value.substr(prefix_len));
		if (args.devices.empty()) {
			std::cerr << "Error: -d AUTO: must list at least one device, e.g. -d AUTO:NPU,CPU" << std::endl;
			return false;
		}
	}
	else {
		if (has_auto_prefix) {
			std::cerr << "Error: the 'AUTO:' prefix is only valid for a '.AUTO' EP. Use -ep "
				<< args.ep_name << kAutoEpSuffix << " or pass a single device." << std::endl;
			return false;
		}
		args.devices = SplitCsv(value);
		if (args.devices.size() != 1) {
			std::cerr << "Error: EP '" << args.ep_name << "' accepts exactly one device, e.g. -d NPU" << std::endl;
			return false;
		}
	}
	return true;
}




void ParseOptions(int& argc, char** argv,CommandLineOptions& args) {
	if (argc < 2) {
		return;
	}
	for (int i = 1; i < argc-1; i++) {
		if (strcmp(argv[i], "-m")==0) {
#ifdef _WIN32
			std::string strpath = argv[++i];
			std::wstring wide_string = std::wstring(strpath.begin(), strpath.end());
			args.model_path= std::basic_string<ORTCHAR_T>(wide_string);
#else
			args.model_path = argv[++i];
#endif
		}
		else if (strcmp(argv[i], "-t") == 0) {
			try {
				args.duration = std::stoi (argv[++i]);
				if (args.duration <= 0) {
					std::cerr << "Error: run time must be a positive integer" << std::endl;
					return;
				}
			}
			catch (const std::exception&) {
				std::cerr << "Error: Invalid number for -t: " << argv[i] << std::endl;
				return;
			}
			
		}
		else if (strcmp(argv[i], "-d") == 0) {
			args.device_arg = argv[++i];
		}
		else if (strcmp(argv[i], "-cg") == 0) {
			args.config_dir = argv[++i];
		}
		else if (strcmp(argv[i], "-ep") == 0) {
			args.ep_name = argv[++i];
		}
		else if (strcmp(argv[i], "-epname") == 0) {
			args.ep_registration_name = argv[++i];
		}
		else if (strcmp(argv[i], "-lib") == 0) {
#ifdef _WIN32
			std::string libpath = argv[++i];
			args.ep_lib_path = std::basic_string<ORTCHAR_T>(std::wstring(libpath.begin(), libpath.end()));
#else
			args.ep_lib_path = argv[++i];
#endif
		}
	}
	return;
}




int main(int argc, char** argv) {
if (argc < 2) {
std::cout << "Usage: ort_run_model.exe -m <onnx_model.onnx> -t <run_time> -d <device>\n"
"  -d   single device (e.g. NPU) for a normal EP, or\n"
"       AUTO:<D1>,<D2> (e.g. AUTO:NPU,CPU) when -ep ends with '.AUTO'.\n"
"       The first device has the highest priority.\n"
"  -ep  EP name, e.g. CPUExecutionProvider, OpenVINOExecutionProvider,\n"
"       OpenVINOExecutionProvider.AUTO (default: OpenVINOExecutionProvider)\n"
"  [-cg <ov_config.json>] [-epname <library_registration_name>] [-lib <plugin_ep_library>]"
<< std::endl;
return -1;
}

CommandLineOptions args;
ParseOptions(argc, argv, args);
if (!ResolveDevices(args)) {
return -1;
}

//onnxruntime setup
Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "example-run-onnx-model");
Ort::SessionOptions session_options;

// ---- Plugin EP (auto-EP) flow ----
// 1) Register the plugin EP library, but only when the requested EP is not already
//    available. Built-in EPs such as CPUExecutionProvider are always present and
//    registering a library under their name fails with "already registered".
auto ep_is_available = [&env](const std::string& name) {
for (const auto& d : env.GetEpDevices()) {
if (name == d.EpName()) return true;
}
return false;
};

bool registered_library = false;
if (IsBuiltInEp(args.ep_name) || ep_is_available(args.ep_name)) {
std::cout << "EP '" << args.ep_name << "' is already available; skipping library registration." << std::endl;
}
else {
try {
env.RegisterExecutionProviderLibrary(args.ep_registration_name.c_str(), args.ep_lib_path);
registered_library = true;
}
catch (const Ort::Exception& exception) {
std::cout << "ERROR registering EP library: " << exception.what() << std::endl;
return -1;
}
}

// 2) Query the devices exposed by the registered EPs.
std::vector<Ort::ConstEpDevice> ep_devices = env.GetEpDevices();

std::cout << "Available EP devices:" << std::endl;
for (const auto& ep_device : ep_devices) {
std::cout << "\t" << ep_device.EpName() << " (vendor: " << ep_device.EpVendor()
<< ", device: " << HardwareDeviceTypeToString(ep_device.Device().Type()) << ")" << std::endl;
}

// Collect the OrtEpDevice instances in the order given on the command line. The order
// matters: for a ".AUTO" meta device EP the first entry is the highest priority device,
// which maps to OpenVINO's AUTO:<D1>,<D2> fallback behaviour - inference starts on a
// lower priority device while a higher priority device is still compiling, then
// transparently switches over once it is ready.
std::vector<Ort::ConstEpDevice> session_ep_devices;
for (const std::string& wanted : args.devices) {
bool found = false;
for (const auto& ep_device : ep_devices) {
if (args.ep_name == ep_device.EpName() &&
wanted == HardwareDeviceTypeToString(ep_device.Device().Type())) {
session_ep_devices.push_back(ep_device);
found = true;
break;
}
}
if (!found) {
std::cout << "WARNING: EP '" << args.ep_name << "' has no device of type '"
<< wanted << "'; skipping it." << std::endl;
}
}

if (session_ep_devices.empty()) {
std::cout << "ERROR: no EP device found for EP '" << args.ep_name
<< "' with -d " << args.device_arg << std::endl;
return -1;
}

// 3) Provide EP specific options and append the selected EP devices.
std::unordered_map<std::string, std::string> ov_options;
if (!args.config_dir.empty()) {
ov_options["load_config"] = args.config_dir;
}

std::cout << "Using EP '" << args.ep_name << "' on device(s): ";
for (size_t i = 0; i < session_ep_devices.size(); ++i) {
if (i) std::cout << ",";
std::cout << HardwareDeviceTypeToString(session_ep_devices[i].Device().Type());
}
std::cout << std::endl;

try {
session_options.AppendExecutionProvider_V2(env, session_ep_devices, ov_options);
}
catch (const Ort::Exception& exception) {
std::cout << "ERROR appending execution provider: " << exception.what() << std::endl;
return -1;
}

int exit_code = 0;
{
auto compile_start = std::chrono::high_resolution_clock::now();
	Ort::Session session(env, args.model_path.c_str(), session_options);
	auto compile_end = std::chrono::high_resolution_clock::now();
	auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(compile_end - compile_start);

	std::cout << "Compilation time: " << duration.count() << " ms" << std::endl;

	Ort::AllocatorWithDefaultOptions allocator;


	InOutInfo input_info;
	InOutInfo output_info;
	GetInOutInfo(input_info, output_info, session, allocator);

	//Create synthic Random Input Tensor
	std::vector<std::vector<float>> input_data_tensors;
	for (size_t i = 0; i < input_info.num_nodes; i++) {
		// Create a single Ort tensor of random numbers
		auto input_shape = input_info.nodes_shape[i];
		int total_number_elements = calculate_product(input_shape);
		std::vector<float> input_tensor_values(total_number_elements);
		std::generate(input_tensor_values.begin(), input_tensor_values.end(),
			[&] { return static_cast<float>(rand() % 255); });
		input_data_tensors.push_back(input_tensor_values);
	}

	//Create input_tensors and other datas for session.run()
	std::vector<Ort::Value> input_tensors;
	Ort::MemoryInfo memory_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);

	std::vector<const char*> input_names_char(input_info.num_nodes, nullptr);
	std::vector<const char*> output_names_char(output_info.num_nodes, nullptr);


	// Keeps the converted fp16 data alive for as long as the tensors reference it.
	std::vector<std::vector<uint16_t>> fp16_storage(input_info.num_nodes);

	for (size_t i = 0; i < input_info.num_nodes; i++) {
		if (input_info.elements_type[i] == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16) {
			fp16_storage[i] = ConvertFloat32ToFloat16(input_data_tensors[i]);
			OrtValue* ortValue = nullptr;
			Ort::ThrowOnError(Ort::GetApi().CreateTensorWithDataAsOrtValue(
				memory_info, fp16_storage[i].data(), fp16_storage[i].size() * sizeof(uint16_t),
				input_info.nodes_shape[i].data(), input_info.nodes_shape[i].size(),
				ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16, &ortValue));
			input_tensors.emplace_back(ortValue);
		}
		else {
			input_tensors.push_back(Ort::Value::CreateTensor<float>(memory_info, input_data_tensors[i].data(),
				input_data_tensors[i].size(), input_info.nodes_shape[i].data(),
				input_info.nodes_shape[i].size()));
		}

		input_names_char[i] = input_info.nodes_name[i].c_str();
	}

	for (size_t i = 0; i < output_info.num_nodes; i++) {
		output_names_char[i] = output_info.nodes_name[i].c_str();
	}


	std::cout << "Running model..." << std::endl;
	try {
		const auto timeout = std::chrono::seconds(args.duration);
		auto start = std::chrono::high_resolution_clock::now();
		auto end = std::chrono::high_resolution_clock::now();
		int cnt = 0;
		while(end-start<=timeout){
			auto output_tensors = session.Run(Ort::RunOptions{ nullptr }, input_names_char.data(),
				input_tensors.data(), input_names_char.size(),
				output_names_char.data(), output_names_char.size());
			cnt++;
			end = std::chrono::high_resolution_clock::now();
		}
		std::cout << "Done!" << std::endl;
		std::cout << "FPS: " << (float)cnt / args.duration << std::endl;
		std::cout << "Average time: " << (float)(args.duration*1000)/cnt <<" ms" << std::endl;
		//std::cout << "output_tensor_shape: " << print_shape(output_tensors[0].GetTensorTypeAndShapeInfo().GetShape()) << std::endl;
	}
	catch (const Ort::Exception& exception) {
		std::cout << "ERROR running model inference: " << exception.what() << std::endl;
		exit_code = -1;
	}
	}  // the session is destroyed here, before the EP library is unregistered

	if (registered_library) {
		env.UnregisterExecutionProviderLibrary(args.ep_registration_name.c_str());
	}

	return exit_code;
}





/*
#include <algorithm>  // std::generate
#include <assert.h>
#include <iostream>
#include <sstream>
#include <vector>
#include <onnxruntime_cxx_api.h>


// pretty prints a shape dimension vector
std::string print_shape(const std::vector<int64_t>& v) {
	std::stringstream ss("");
	for (size_t i = 0; i < v.size() - 1; i++)
		ss << v[i] << "x";
	ss << v[v.size() - 1];
	return ss.str();
}

int calculate_product(const std::vector<int64_t>& v) {
	int total = 1;
	for (auto& i : v) total *= i;
	return total;
}

using namespace std;

int main(int argc, char** argv) {
	if (argc != 2) {
		cout << "Usage: model-explorer.exe <onnx_model.onnx>" << endl;
		return -1;
	}

#ifdef _WIN32
	std::string str = argv[1];
	std::wstring wide_string = std::wstring(str.begin(), str.end());
	std::basic_string<ORTCHAR_T> model_file = std::basic_string<ORTCHAR_T>(wide_string);
#else
	std::string model_file = argv[1];
#endif

	// onnxruntime setup
	Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "example-model-explorer");
	Ort::SessionOptions session_options;
	//Appending OpenVINO Execution Provider API
#ifdef USE_OPENVINO
  // Using OPENVINO backend
	std::unordered_map<std::string, std::string> options;
	options["device_type"] = "CPU";
	std::cout << "OpenVINO device type is set to: " << options["device_type"] << std::endl;
	session_options.AppendExecutionProvider_OpenVINO_V2(options);
#endif
	Ort::Session session(env, model_file.c_str(), session_options);
	Ort::AllocatorWithDefaultOptions allocator;

	size_t num_input_nodes = session.GetInputCount();
	std::vector<std::string> input_names;
	std::vector<std::vector<int64_t>> input_shapes;

	cout << "Input Node Name/Shape (" << num_input_nodes << "):" << endl;
	for (size_t i = 0; i < num_input_nodes; i++) {
		// Get input name
		auto input_name = session.GetInputNameAllocated(i, allocator);
		input_names.push_back(std::string(input_name.get()));

		// Get input shape
		Ort::TypeInfo input_type_info = session.GetInputTypeInfo(i);
		auto input_tensor_info = input_type_info.GetTensorTypeAndShapeInfo();
		std::vector<int64_t> input_dims = input_tensor_info.GetShape();
		input_shapes.push_back(input_dims);

		cout << "\t" << input_names[i] << " : " << print_shape(input_shapes[i]) << endl;

	}

	size_t num_output_nodes = session.GetOutputCount();
	std::vector<std::string> output_names;
	std::vector<std::vector<int64_t>> output_shapes;

	cout << "Output Node Name/Shape (" << num_output_nodes << "):" << endl;
	for (size_t i = 0; i < num_output_nodes; i++) {
		// Get output name
		auto output_name = session.GetOutputNameAllocated(i, allocator);
		output_names.push_back(std::string(output_name.get()));

		// Get output shape
		Ort::TypeInfo output_type_info = session.GetOutputTypeInfo(i);
		auto output_tensor_info = output_type_info.GetTensorTypeAndShapeInfo();
		std::vector<int64_t> output_dims = output_tensor_info.GetShape();
		output_shapes.push_back(output_dims);

		cout << "\t" << output_names[i] << " : " << print_shape(output_shapes[i]) << endl;

	}

	assert(input_names.size() == 1 && output_names.size() == 1);

	// Create a single Ort tensor of random numbers
	auto input_shape = input_shapes[0];
	int total_number_elements = calculate_product(input_shape);
	std::vector<float> input_tensor_values(total_number_elements);
	std::generate(input_tensor_values.begin(), input_tensor_values.end(), [&] { return rand() % 255; });

	// Create input tensor
	Ort::MemoryInfo memory_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
	std::vector<Ort::Value> input_tensors;
	input_tensors.push_back(Ort::Value::CreateTensor<float>(memory_info, input_tensor_values.data(),
		input_tensor_values.size(), input_shape.data(),
		input_shape.size()));

	// double-check the dimensions of the input tensor
	assert(input_tensors[0].IsTensor() &&
		input_tensors[0].GetTensorTypeAndShapeInfo().GetShape() == input_shape);
	cout << "\ninput_tensor shape: " << print_shape(input_tensors[0].GetTensorTypeAndShapeInfo().GetShape()) << endl;

	// Create input/output name arrays for Run()
	std::vector<const char*> input_names_char(input_names.size(), nullptr);
	std::vector<const char*> output_names_char(output_names.size(), nullptr);

	for (size_t i = 0; i < input_names.size(); i++) {
		input_names_char[i] = input_names[i].c_str();
	}
	for (size_t i = 0; i < output_names.size(); i++) {
		output_names_char[i] = output_names[i].c_str();
	}

	// pass data through model
	cout << "Running model...";
	try {
		auto output_tensors = session.Run(Ort::RunOptions{ nullptr }, input_names_char.data(),
			input_tensors.data(), input_names_char.size(),
			output_names_char.data(), output_names_char.size());
		cout << "done" << endl;

		// double-check the dimensions of the output tensors
		assert(output_tensors.size() == output_names.size() && output_tensors[0].IsTensor());
		cout << "output_tensor_shape: " << print_shape(output_tensors[0].GetTensorTypeAndShapeInfo().GetShape()) << endl;

	}
	catch (const Ort::Exception& exception) {
		cout << "ERROR running model inference: " << exception.what() << endl;
		exit(-1);
	}

	return 0;

}
*/

