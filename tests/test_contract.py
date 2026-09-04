from main import app


def test_identify_and_gallery_contracts_are_documented():
    schema = app.openapi()
    assert schema["paths"]["/identify-face"]["post"]
    assert schema["paths"]["/internal/v1/galleries/{site_code}"]["put"]
    assert schema["paths"]["/health/ready"]["get"]

    route_methods = {
        (path, method)
        for path, operations in schema["paths"].items()
        for method in operations
        if method in {"get", "post", "put", "patch", "delete"}
    }
    assert ("/identify-face", "post") in route_methods
    assert ("/internal/v1/galleries/{site_code}", "put") in route_methods
    assert ("/health/ready", "get") in route_methods


def test_identify_response_schema_contains_ims_compatibility_fields():
    response_schema = app.openapi()["components"]["schemas"]["IdentifyFaceResponse"]
    for field in ["matched", "liveness", "similarity", "employee_id", "reason_code", "model_version", "gallery_version"]:
        assert field in response_schema["properties"]
