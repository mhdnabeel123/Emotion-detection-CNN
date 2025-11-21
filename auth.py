import streamlit as st
import json
import hashlib
import os
import re
from datetime import datetime

# User data storage
USER_DATA_FILE = "users.json"

def load_users():
    """Load user data from JSON file"""
    if os.path.exists(USER_DATA_FILE):
        with open(USER_DATA_FILE, 'r') as f:
            return json.load(f)
    return {}

def save_users(users):
    """Save user data to JSON file"""
    with open(USER_DATA_FILE, 'w') as f:
        json.dump(users, f, indent=4)

def hash_password(password):
    """Hash password using SHA-256"""
    return hashlib.sha256(password.encode()).hexdigest()

def validate_email(email):
    """Validate email format"""
    pattern = r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$'
    return re.match(pattern, email) is not None

def validate_password(password):
    """Validate password strength"""
    if len(password) < 6:
        return False, "Password must be at least 6 characters long"
    return True, ""

def register_user(email, password, name):
    """Register a new user"""
    users = load_users()
    
    if email in users:
        return False, "Email already registered"
    
    if not validate_email(email):
        return False, "Invalid email format"
    
    is_valid, msg = validate_password(password)
    if not is_valid:
        return False, msg
    
    users[email] = {
        'password_hash': hash_password(password),
        'name': name,
        'registration_date': datetime.now().isoformat(),
        'login_count': 0,
        'last_login': None
    }
    
    save_users(users)
    return True, "Registration successful"

def login_user(email, password):
    """Authenticate user"""
    users = load_users()
    
    if email not in users:
        return False, "User not found"
    
    if users[email]['password_hash'] != hash_password(password):
        return False, "Invalid password"
    
    # Update login stats
    users[email]['login_count'] += 1
    users[email]['last_login'] = datetime.now().isoformat()
    save_users(users)
    
    return True, "Login successful"

def get_user_stats(email):
    """Get user statistics"""
    users = load_users()
    if email in users:
        return users[email]
    return None