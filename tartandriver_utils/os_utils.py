import io
import os
import numpy as np
import yaml

class YamlLoader(yaml.SafeLoader):
    """
    YAML Loader to loading YAMLs with nested YAMLs

    Example usage:
    Consider two separate yamls:

    `foo.yaml`:
    ```
    a: 1
    b: ['hello', 'there']
    c: !include bar.yaml
    ```
    
    `bar.yaml`:
    ```
    x: 42
    y:
    - 'General'
    - 'Kenobi'
    ```
    
    We automatically loaded nested YAMLs like so:
    ```
    from tartandriver_utils.os_utils import YamlLoader
    with open('conf1.yaml', 'r') as f:
        config = yaml.load(f, YamlLoader)
    ```
    Resulting config
    ```
    print(config)
    { 'a': 1,
      'b': ['hello', 'there'],
      'c': {'x': 42, 'y': ['General', 'Kenobi']}
    }
    ```

    Env vars ($VAR / ${VAR}) are expanded in the file and every !include-d file.
    Values tagged !secret are loaded as a Secret (see below):
    ```
    password: !secret $RTK_RENEGADE_PASS
    ```
    """

    def __init__(self, stream):

        self._root = os.path.split(stream.name)[0]

        super(YamlLoader, self).__init__(stream)
        super(YamlLoader, self).add_constructor('!include', YamlLoader.include)
        super(YamlLoader, self).add_constructor('!listcat', YamlLoader.listcat)
        super(YamlLoader, self).add_constructor('!secret', YamlLoader.secret)

    def include(self, node):

        filename = os.path.join(self._root, self.construct_scalar(node))
        return load_yaml(filename)

    def listcat(self, node):
        out = []
        #need this to work with w/ include and explicit
        value = self.construct_sequence(node, deep=True)
        for x in value:
            out.extend(x)
        return out

    def secret(self, node):
        ref = self.construct_scalar(node)

        # must be $VAR or ${VAR}
        name = ref[1:].strip('{}') if ref.startswith('$') else ''
        if not name.isidentifier():
            raise yaml.constructor.ConstructorError(
                None, None, "!secret {}: expected a single $VAR or ${{VAR}}".format(ref), node.start_mark)
        if name not in os.environ:
            raise yaml.constructor.ConstructorError(
                None, None,
                "!secret {}: env var not set (e.g. source docker/rtk_ntrip_creds.sh)".format(ref),
                node.start_mark)
        return Secret(os.environ[name], ref)


class Secret(str):
    """
    A string loaded from a !secret env var reference. It IS the real value
    (usable anywhere a str is), but remembers the reference (e.g.
    '$RTK_RENEGADE_PASS') so it is never written out in plaintext:
      - repr (and so printing a dict/config) shows <secret $RTK_RENEGADE_PASS>
      - yaml.dump / yaml.safe_dump write it back as !secret $RTK_RENEGADE_PASS
      - generate_tmuxp_config writes the reference into shell commands
    str()/f-strings/string methods still give the real value.
    """
    def __new__(cls, value, ref):
        obj = super().__new__(cls, value)
        obj.ref = ref
        return obj

    def __getnewargs__(self):
        # keeps deepcopy/pickle working with the extra ref arg
        return (str(self), self.ref)

    def __repr__(self):
        return '<secret {}>'.format(self.ref)

def _represent_secret(dumper, data):
    return dumper.represent_scalar('!secret', data.ref)

yaml.add_representer(Secret, _represent_secret)
yaml.add_representer(Secret, _represent_secret, Dumper=yaml.SafeDumper)

def expand_env_vars(text):
    """
    os.path.expandvars, but skips lines containing !secret
    (YamlLoader.secret needs the unexpanded reference).
    """
    return ''.join(
        line if '!secret' in line else os.path.expandvars(line)
        for line in text.splitlines(keepends=True)
    )

def load_yaml(fp):
    # identify and expand any env vars (except !secret ones)
    with open(fp,"r") as f:
       content = expand_env_vars(f.read())
    # turn string content into stream for loader
    stream = io.StringIO(content)
    stream.name = fp
    return yaml.load(stream, YamlLoader)

def save_yaml(config, fp):
    with open(fp, 'w') as fh:
        yaml.dump(config, fh, default_flow_style=False)

def is_rosbag_dir(fp):
    """
    Determine if a dir is a valid rosbag (check for mcaps and metadata.yaml)
    """
    if not os.path.isdir(fp):
        return False
    
    dir_files = os.listdir(fp)

    has_metadata = "metadata.yaml" in dir_files
    has_mcaps = any([df[-5:] == ".mcap" for df in dir_files])

    return has_metadata and has_mcaps

def is_kitti_dir(fp):
    """
    Determine if a dir is a valid rosbag (check for target_timestamps.txt)
    """
    if not os.path.isdir(fp):
        return False

    dir_files = os.listdir(fp)

    has_timestamps = "target_timestamps.txt" in dir_files

    return has_timestamps

def kitti_n_frames(dir):
    """
    Get the number of frames in a KITTI dataset
    """
    if os.path.exists(os.path.join(dir, 'target_timestamps.txt')):
        return np.loadtxt(os.path.join(dir, 'target_timestamps.txt')).shape[0]
    
    elif os.path.exists(os.path.join(dir, 'timestamps.txt')):
        return np.loadtxt(os.path.join(dir, 'timestamps.txt')).shape[0]