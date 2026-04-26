import pytest
import requests
import json
import time

BASE_URL = "http://localhost:8000"

def test_normal_transaction():
    """Test Case 1: Normal transaction should be allowed"""
    response = requests.post(f"{BASE_URL}/predict", json={
        "sender_mobile": "C123456789",
        "receiver_mobile": "C987654321",
        "amount": 1000,
        "transaction_type": "PAYMENT",
        "location": "Mumbai"
    })
    assert response.status_code == 200
    result = response.json()
    assert result['probability'] < 0.5  # Should be low probability
    assert result['action'] == 'allow'

def test_large_transaction():
    """Test Case 2: Large transaction should trigger warning"""
    response = requests.post(f"{BASE_URL}/predict", json={
        "sender_mobile": "C123456789",
        "receiver_mobile": "C987654321",
        "amount": 500000,
        "transaction_type": "TRANSFER",
        "location": "Mumbai"
    })
    result = response.json()
    assert result['risk_score'] > 30
    assert result['action'] in ['warn', 'block']

def test_fraudulent_pattern():
    """Test Case 3: Multiple fraud indicators should block"""
    # First transaction
    requests.post(f"{BASE_URL}/predict", json={
        "sender_mobile": "C999999999",
        "receiver_mobile": "C111111111",
        "amount": 100000,
        "location": "Unknown"
    })
    
    # Second transaction (same sender, different receiver - burst)
    response = requests.post(f"{BASE_URL}/predict", json={
        "sender_mobile": "C999999999",
        "receiver_mobile": "C222222222",
        "amount": 200000,
        "location": "Unknown"
    })
    result = response.json()
    assert result['risk_score'] > 50

def test_data_masking():
    """Test Case 4: Mobile numbers should be masked for privacy"""
    response = requests.post(f"{BASE_URL}/predict", json={
        "sender_mobile": "C123456789",
        "receiver_mobile": "C987654321",
        "amount": 1000
    })
    result = response.json()
    assert 'X' in result['masked_sender']
    assert len(result['masked_sender']) == 10

def test_spam_reporting_system():
    """Test Case 5: Spam reporting should trigger alerts"""
    # Report a number 3 times
    for i in range(3):
        response = requests.post(f"{BASE_URL}/report_spam", json={
            "mobile_number": "C999999999",
            "reason": "Fraudulent activity"
        })
        assert response.status_code == 200
    
    # Check if alert triggered
    response = requests.get(f"{BASE_URL}/alerts")
    alerts = response.json()
    assert len(alerts['alerted_numbers']) > 0

def test_probability_output():
    """Test Case 6: Model should output probabilities (0.567 format, not just 0/1)"""
    response = requests.post(f"{BASE_URL}/predict", json={
        "sender_mobile": "C123456789",
        "receiver_mobile": "C987654321",
        "amount": 75000,
        "location": "Mumbai"
    })
    result = response.json()
    
    # Probability should be a float between 0 and 1
    assert isinstance(result['probability'], float)
    assert 0 <= result['probability'] <= 1
    
    # Should have decimal places (like 0.567, not just 0 or 1)
    prob_str = str(result['probability'])
    if '.' in prob_str:
        decimal_places = len(prob_str.split('.')[1])
        assert decimal_places >= 3  # At least 3 decimal places
    
    print(f"✅ Probability output: {result['probability']} (not just 0/1)")

def test_all_detection_features():
    """Test Case 7: All 5 detection features should be present"""
    response = requests.post(f"{BASE_URL}/predict", json={
        "sender_mobile": "C555555555",
        "receiver_mobile": "C666666666",
        "amount": 200000,
        "location": "Delhi"
    })
    result = response.json()
    
    features = result.get('detection_features', {})
    expected_features = ['is_dormant', 'is_large_txn', 'is_new_receiver', 
                         'has_location_anomaly', 'is_burst']
    
    for feature in expected_features:
        assert feature in features, f"Missing feature: {feature}"
    
    print("✅ All 5 detection features implemented")

def test_action_system():
    """Test Case 8: Action system (allow/warn/block) should work"""
    # Normal transaction - allow
    normal = requests.post(f"{BASE_URL}/predict", json={
        "sender_mobile": "C777777777",
        "receiver_mobile": "C888888888",
        "amount": 500
    }).json()
    assert normal['action'] == 'allow'
    
    # Suspicious transaction - warn
    suspicious = requests.post(f"{BASE_URL}/predict", json={
        "sender_mobile": "C777777777",
        "receiver_mobile": "C999999999",
        "amount": 150000
    }).json()
    assert suspicious['action'] in ['warn', 'block']
    
    print("✅ Action system working")

# Run all tests
if __name__ == "__main__":
    pytest.main([__file__, "-v"])