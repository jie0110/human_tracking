from setuptools import setup
import os
from glob import glob

package_name = 'human_tracking_depth'

setup(
    name=package_name,
    version='0.1.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'),
            glob('launch/*.launch.py')),
        (os.path.join('share', package_name, 'config'),
            glob('config/*.yaml')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='jiewang',
    maintainer_email='wangjie19990110@gmail.com',
    description='3D human tracking via YOLO11 + LiDAR depth projection',
    license='Apache-2.0',
    entry_points={
        'console_scripts': [
            'human_tracking_depth_node = human_tracking_depth.human_tracking_depth_node:main',
        ],
    },
)
