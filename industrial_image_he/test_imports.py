import sys
import os
sys.path.insert(0, os.path.abspath('.'))

print("Testing module imports...")

success_count = 0
total_count = 0

# Test each module
modules_to_test = [
    ('backend.models.user', 'User'),
    ('backend.modules.image_preprocess', 'ImagePreprocessor'),
    ('backend.modules.feature_extraction', 'FeatureExtractor'),
    ('backend.modules.homomorphic_encryption', 'HomomorphicEncryption'),
    ('backend.modules.encrypted_classification', 'EncryptedDomainClassifier'),
    ('backend.modules.performance_evaluation', 'PerformanceEvaluator'),
    ('backend', 'create_app')
]

for module_path, class_or_func in modules_to_test:
    total_count += 1
    try:
        if module_path == 'backend':
            from backend import create_app
            print(f"OK: {class_or_func} imported successfully from {module_path}")
            success_count += 1
        else:
            module = __import__(module_path, fromlist=[class_or_func])
            klass = getattr(module, class_or_func)
            print(f"OK: {class_or_func} imported successfully from {module_path}")
            success_count += 1
    except ImportError as e:
        print(f"ERROR: Failed to import {class_or_func} from {module_path}: {e}")
    except Exception as e:
        print(f"ERROR: Unexpected error importing {class_or_func} from {module_path}: {e}")

print(f"\nImport test complete: {success_count}/{total_count} modules imported successfully")

if success_count == total_count:
    print("All modules imported successfully!")
else:
    print("Some modules failed to import.")