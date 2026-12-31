from glob import glob

from setuptools import setup

name = "robodog_ros"
setup(
    name=name,
    version="1.0.0",
    packages=[name],
    install_requires=["setuptools"],
    zip_safe=True,
    license="MIT",
    description="The robodog as ROS 2 nodes",
    maintainer="Dnyanesh Walwadkar",
    maintainer_email="dnyanshwalwadkar@users.noreply.github.com",
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + name]),
        ("share/" + name, ["package.xml"]),
        *[(f"share/{name}/{d}", glob(d + "/*")) for d in ("launch", "config", "urdf")],
    ],
    entry_points={"console_scripts": [f"dog = {name}.dog:main", f"explore = {name}.explore:main"]},
)
