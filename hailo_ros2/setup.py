from setuptools import find_packages, setup

import os
from glob import glob


package_name = 'hailo_ros2'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        
        (os.path.join('share', package_name, 'launch'),
        glob('launch/*.py')),

    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='drone',
    maintainer_email='drone@todo.todo',
    description='TODO: Package description',
    license='TODO: License declaration',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
           'hailo_video_node = hailo_ros2.hailo_video_node:main',
            't_code = hailo_ros2.t_code:main',
            'y_detect = hailo_ros2.y_detect:main',
            'send_data_any_wifi = hailo_ros2.send_data_any_wifi:main',            
        ],
    },
)
