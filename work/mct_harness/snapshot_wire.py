"""Private multiprocessing transport for snapshots from the configured native engine."""
import copyreg
import io
import pickle


def _path_from_table(info_type, key, attribute, index):
    value=getattr(info_type.get(key),attribute)
    return value if index is None else value[index]


class SnapshotWire:
    def __init__(self):
        from slides import SlideInfo, SlidePath, WifiInfo
        self.paths={}
        for cls,attributes in ((SlideInfo,('path','real_path')),(WifiInfo,('di_real_path',))):
            for info in cls.get_all():
                for attribute in attributes:
                    value=getattr(info,attribute)
                    entries=enumerate(value) if isinstance(value,tuple) else [(None,value)]
                    for index,path in entries:
                        self.paths[id(path)]=(path,(cls,info.key,attribute,index))
        self.reducers=copyreg.dispatch_table.copy()
        self.reducers.update({SlideInfo:self.reduce_info,WifiInfo:self.reduce_info,SlidePath:self.reduce_path})

    @staticmethod
    def reduce_info(info):
        cls=type(info)
        try:
            canonical=cls.get(info.key)
        except KeyError:
            canonical=None
        if canonical is info:
            return cls.get,(info.key,)
        return info.__reduce_ex__(pickle.HIGHEST_PROTOCOL)

    def reduce_path(self,path):
        entry=self.paths.get(id(path))
        if entry and entry[0] is path:
            return _path_from_table,entry[1]
        return path.__reduce_ex__(pickle.HIGHEST_PROTOCOL)

    def dumps(self,value):
        stream=io.BytesIO()
        writer=pickle.Pickler(stream,protocol=pickle.HIGHEST_PROTOCOL)
        writer.dispatch_table=self.reducers
        writer.dump(value)
        return stream.getvalue()
