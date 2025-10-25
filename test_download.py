#!/usr/bin/env python3
"""
Test script to verify the updated download functionality with resume support.
"""

import sys
import os
sys.path.append('/homeL/1sliu/dataHDD/1sliu/flower_vla_calvin/LIBERO')

from libero.libero.utils import download_utils

def test_download():
    """Test downloading a single dataset with resume functionality."""
    
    # Set download directory
    download_dir = "/dataHDD/1sliu/1sliu/flower_vla_calvin/LIBERO/datasets"
    
    print("Testing LIBERO dataset download with resume functionality...")
    print(f"Download directory: {download_dir}")
    
    try:
        # Test downloading libero_object dataset
        print("\n=== Testing libero_object download ===")
        download_utils.libero_dataset_download(
            datasets="libero_object",
            download_dir=download_dir,
            use_huggingface=True,
            max_retries=3
        )
        
        print("\n=== Download completed successfully! ===")
        
        # Check if dataset exists
        download_utils.check_libero_dataset(download_dir=download_dir)
        
    except Exception as e:
        print(f"Download failed: {str(e)}")
        return False
    
    return True

if __name__ == "__main__":
    success = test_download()
    if success:
        print("\n✅ Test completed successfully!")
    else:
        print("\n❌ Test failed!")
        sys.exit(1)
