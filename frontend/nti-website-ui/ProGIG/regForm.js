


var facGrad = ` <div class="row">
                    <div class="col-xl">
                        <div>
                            <label for="gradYear" class="form-label">سنة التخرج *</label>
                            <input class="form-control" name="gradYear" type="text" id="gradYear">
                            <div class="val" id="dgradYear"></div>
                        </div>
                    </div>
                    <div class="col-xl">
                        <div>
                            <label for="fac" class="form-label">الكلية  *</label>
                            <input class="form-control" name="fac" type="text" id="fac">
                            <div class="val" id="dfac"></div>
                        </div>
                    </div>
                </div>
                <div class="row">
                    <div class="col-12">
                        <div>
                            <label for="univ" class="form-label"> الجامعة *</label>
                            <input class="form-control" name="univ" type="text" id="univ">
                            <div class="val" id="duniv"></div>
                        </div>
                    </div>
                </div>`;

var facStud = `<div class="row">
                    <div class="col-xl">
                        <div>
                            <label for="studyYear" class="form-label">السنة الدراسية  *</label>
                            <select name="studyYear" class="form-select" id="studyYear">
                                <option value="-1" selected disabled>--- اختر السنة الدراسية ---</option>
                                <option value="S1">الفرقة الاولي</option>
                                <option value="S2">الفرقة الثانية</option>
                                <option value="S3">الفرقة الثالثة</option>
                                <option value="S4">الفرقة الرابعة</option>
                            </select>
                            <div class="val" id="dstudyYear"></div>
                        </div>
                    </div>
                    <div class="col-xl">
                        <div>
                            <label for="fac" class="form-label">الكلية  *</label>
                            <input class="form-control" name="fac" type="text" id="fac">
                            <div class="val" id="dfac"></div>
                        </div>
                    </div>
                </div>
                <div class="row">
                    <div class="col-12">
                        <div>
                            <label for="univ" class="form-label"> الجامعة *</label>
                            <input class="form-control" name="univ" type="text" id="univ">
                            <div class="val" id="duniv"></div>
                        </div>
                    </div>
                </div>`;


var schoolStu = `<div class="row">
                    <div class="col-xl">
                        <div>
                            <label for="studyYear" class="form-label">السنة الدراسية  *</label>
                            <select name="studyYear" class="form-select" id="studyYear">
                                <option value="-1" selected disabled>--- اختر السنة الدراسية ---</option>
                                <option value="perp1">الصف الأول الاعدادي</option>
                                <option value="perp2">الصف الثاني الاعدادي</option>
                                <option value="perp3">الصف الثالث الاعدادي</option>
                                <option value="sec1">الصف الأول الثانوي</option>
                                <option value="sec2">الصف الثاني الثانوي</option>
                                <option value="sec3">الصف الثالث الثانوي</option>
                            </select>
                            <div class="val" id="dstudyYear"></div>
                        </div>
                    </div>
                    <div class="col-xl">
                        <div>
                            <label for="school" class="form-label">اسم المدرسة  *</label>
                            <input class="form-control" name="school" type="text" id="school">
                            <div class="val" id="dschool"></div>
                        </div>
                    </div>
                </div>`;

var sel = document.getElementById('grad');
sel.addEventListener('change', function(){
    if(sel.value=='facGrad'){
        document.getElementById('optData').innerHTML = facGrad;
    }
    else if (sel.value=='facStu'){
          document.getElementById('optData').innerHTML = facStud;   
     }
    else if (sel.value=='schStu'){
          document.getElementById('optData').innerHTML = schoolStu;  
     }
});
