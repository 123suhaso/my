#!/usr/bin/env python3
"""
Database Setup Script for LLM-APM

This script helps you set up the PostgreSQL database for LLM-APM monitoring.
It creates the necessary database, user, and tables.
"""

import os
import sys
import logging
import getpass
from typing import Optional

import psycopg2
from psycopg2.extensions import ISOLATION_LEVEL_AUTOCOMMIT
from sqlalchemy import create_engine

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from llm_apm.storage.postgresql import Base
from llm_apm.config.settings import config

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DatabaseSetup:
    """Database setup utility class"""
    
    def __init__(self):
        self.admin_host = input("PostgreSQL host [localhost]: ").strip() or "localhost"
        self.admin_port = input("PostgreSQL port [5432]: ").strip() or "5432"
        self.admin_user = input("PostgreSQL admin user [postgres]: ").strip() or "postgres"
        self.admin_password = getpass.getpass("PostgreSQL admin password: ")
        
        # LLM-APM database settings
        self.llm_apm_db = input("LLM-APM database name [llm_apm]: ").strip() or "llm_apm"
        self.llm_apm_user = input("LLM-APM user name [llm_apm_user]: ").strip() or "llm_apm_user"
        self.llm_apm_password = getpass.getpass("LLM-APM user password: ")
        
    def create_database_and_user(self) -> bool:
        """Create database and user for LLM-APM"""
        try:
            # Connect as admin user
            conn = psycopg2.connect(
                host=self.admin_host,
                port=self.admin_port,
                user=self.admin_user,
                password=self.admin_password,
                database='postgres'
            )
            conn.set_isolation_level(ISOLATION_LEVEL_AUTOCOMMIT)
            cursor = conn.cursor()
            
            logger.info(f"Creating database '{self.llm_apm_db}'...")
            
            # Check if database exists
            cursor.execute(
                "SELECT 1 FROM pg_database WHERE datname = %s",
                (self.llm_apm_db,)
            )
            if cursor.fetchone():
                logger.warning(f"Database '{self.llm_apm_db}' already exists")
            else:
                cursor.execute(f'CREATE DATABASE "{self.llm_apm_db}"')
                logger.info(f"Database '{self.llm_apm_db}' created successfully")
            
            logger.info(f"Creating user '{self.llm_apm_user}'...")
            
            # Check if user exists
            cursor.execute(
                "SELECT 1 FROM pg_user WHERE usename = %s",
                (self.llm_apm_user,)
            )
            if cursor.fetchone():
                logger.warning(f"User '{self.llm_apm_user}' already exists")
                # Update password
                cursor.execute(
                    f'ALTER USER "{self.llm_apm_user}" WITH PASSWORD %s',
                    (self.llm_apm_password,)
                )
                logger.info(f"Password updated for user '{self.llm_apm_user}'")
            else:
                cursor.execute(
                    f'CREATE USER "{self.llm_apm_user}" WITH PASSWORD %s',
                    (self.llm_apm_password,)
                )
                logger.info(f"User '{self.llm_apm_user}' created successfully")
            
            # Grant privileges
            logger.info(f"Granting privileges to '{self.llm_apm_user}'...")
            cursor.execute(
                f'GRANT ALL PRIVILEGES ON DATABASE "{self.llm_apm_db}" TO "{self.llm_apm_user}"'
            )
            
            cursor.close()
            conn.close()
            
            logger.info("Database and user setup completed successfully!")
            return True
            
        except Exception as e:
            logger.error(f"Failed to create database and user: {e}")
            return False
    
    def create_tables(self) -> bool:
        """Create LLM-APM tables"""
        try:
            # Build connection URL
            connection_url = (
                f"postgresql://{self.llm_apm_user}:{self.llm_apm_password}@"
                f"{self.admin_host}:{self.admin_port}/{self.llm_apm_db}"
            )
            
            logger.info("Creating LLM-APM tables...")
            
            # Create engine and tables
            engine = create_engine(connection_url)
            Base.metadata.create_all(bind=engine)
            
            logger.info("Tables created successfully!")
            
            # Test connection
            with engine.connect() as conn:
                result = conn.execute("SELECT 1 as test")
                logger.info("Database connection test passed")
            
            engine.dispose()
            return True
            
        except Exception as e:
            logger.error(f"Failed to create tables: {e}")
            return False
    
    def generate_env_file(self):
        """Generate .env file with database configuration"""
        env_content = f"""# LLM-APM Database Configuration
LLM_APM_POSTGRESQL_HOST={self.admin_host}
LLM_APM_POSTGRESQL_PORT={self.admin_port}
LLM_APM_POSTGRESQL_DATABASE={self.llm_apm_db}
LLM_APM_POSTGRESQL_USERNAME={self.llm_apm_user}
LLM_APM_POSTGRESQL_PASSWORD={self.llm_apm_password}

# Other LLM-APM Configuration
LLM_APM_ENABLE_MONITORING=true
LLM_APM_SAMPLING_RATE=1.0
LLM_APM_PROMETHEUS_PORT=8000
LLM_APM_ERROR_RATE_THRESHOLD=0.05
LLM_APM_LATENCY_THRESHOLD_MS=3000

# Azure OpenAI Configuration (update with your values)
AZURE_OPENAI_API_KEY=your-api-key-here
AZURE_OPENAI_ENDPOINT=https://your-resource.openai.azure.com/
AZURE_OPENAI_API_VERSION=2024-12-01-preview
AZURE_OPENAI_DEPLOYMENT=gpt-4o-mini
"""
        
        env_file_path = ".env"
        if os.path.exists(env_file_path):
            backup_path = f"{env_file_path}.backup"
            os.rename(env_file_path, backup_path)
            logger.info(f"Existing .env file backed up to {backup_path}")
        
        with open(env_file_path, 'w') as f:
            f.write(env_content)
        
        logger.info(f"Environment configuration written to {env_file_path}")
        logger.info("Please update the Azure OpenAI credentials in the .env file")
    
    def test_connection(self) -> bool:
        """Test the database connection"""
        try:
            from llm_apm.storage.postgresql import PostgreSQLStorage
            
            # Temporarily set config values
            original_values = {}
            original_values['postgresql_host'] = config.postgresql_host
            original_values['postgresql_port'] = config.postgresql_port
            original_values['postgresql_database'] = config.postgresql_database
            original_values['postgresql_username'] = config.postgresql_username
            original_values['postgresql_password'] = config.postgresql_password
            
            # Set new values
            config.postgresql_host = self.admin_host
            config.postgresql_port = int(self.admin_port)
            config.postgresql_database = self.llm_apm_db
            config.postgresql_username = self.llm_apm_user
            config.postgresql_password = self.llm_apm_password
            
            # Test storage
            storage = PostgreSQLStorage()
            if storage.health_check():
                logger.info("✓ Database connection test successful!")
                success = True
            else:
                logger.error("✗ Database connection test failed!")
                success = False
            
            storage.close()
            
            # Restore original values
            for key, value in original_values.items():
                setattr(config, key, value)
            
            return success
            
        except Exception as e:
            logger.error(f"Connection test failed: {e}")
            return False


def main():
    """Main setup function"""
    print("🗄️  LLM-APM Database Setup")
    print("=" * 50)
    print()
    
    print("This script will help you set up PostgreSQL for LLM-APM monitoring.")
    print("You'll need PostgreSQL admin credentials to create the database and user.")
    print()
    
    setup = DatabaseSetup()
    
    print("\n📋 Setup Summary:")
    print(f"  Host: {setup.admin_host}:{setup.admin_port}")
    print(f"  Database: {setup.llm_apm_db}")
    print(f"  User: {setup.llm_apm_user}")
    print()
    
    if input("Proceed with setup? (y/N): ").lower() != 'y':
        print("Setup cancelled.")
        return
    
    # Step 1: Create database and user
    print("\n🔧 Step 1: Creating database and user...")
    if not setup.create_database_and_user():
        print("❌ Database setup failed. Please check your credentials and try again.")
        return
    
    # Step 2: Create tables
    print("\n📋 Step 2: Creating tables...")
    if not setup.create_tables():
        print("❌ Table creation failed. Please check the database configuration.")
        return
    
    # Step 3: Generate environment file
    print("\n📁 Step 3: Generating environment configuration...")
    setup.generate_env_file()
    
    # Step 4: Test connection
    print("\n🧪 Step 4: Testing database connection...")
    if setup.test_connection():
        print("\n🎉 Database setup completed successfully!")
        print("\nNext steps:")
        print("1. Update the Azure OpenAI credentials in the .env file")
        print("2. Install the llm-apm package: pip install -e .")
        print("3. Run your FastAPI application with LLM-APM monitoring")
        print("\nExample:")
        print("  python examples/fastapi_integration.py")
    else:
        print("\n❌ Setup completed but connection test failed.")
        print("Please check your configuration and try the test again.")
    
    print("\n📖 For more information, see the README.md file.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nSetup interrupted by user.")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Unexpected error: {e}")
        sys.exit(1)