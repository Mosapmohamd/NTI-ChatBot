function res() {
	var rst=document.getElementsByClassName("val");
	for(var i = 0; i < rst.length; i++){
		rst[i].innerHTML="";
    }
}

function vstuname() {
	var aname=document.getElementById("stuname");
	var daname=document.getElementById("dstuname");
	var splChars = "\/*|,\":<>[]{}?!-_=+`\';()@&$#%\\";	
	
	
	if (aname.value.length<10) {
		daname.innerHTML = 'برجاء إدخال الاسم الرباعي باللغة العربية';
		aname.focus();
		return false;
	}
	
	for (var x=0; x<aname.value.length; x++) {
		if (splChars.indexOf(aname.value.charAt(x)) != -1){
			daname.innerHTML = 'اسم غير صحيح';
			aname.focus();
			return false;
		}
	}
	
	for(var i=0;i<aname.value.length;i++) {
		var cc=aname.value.charAt(i)
		if ((cc >= 'a' && cc <= 'z')||(cc >= 'A' && cc <= 'Z')) {
			daname.innerHTML = 'اسم غير صحيح';
			aname.focus();
			return false;
		}
		else if((cc >= '0' && cc <= '9')){
			daname.innerHTML = 'اسم غير صحيح';
			aname.focus();
			return false;
		}
	}
	return true;
}

function vnid() {
	var nid = document.getElementById("nid");
	var dnid = document.getElementById("dnid");
	var nidval = nid.value.trim();
	nid.value = nidval;

	if (nidval==''){
		dnid.innerHTML = 'برجاء ادخال الرقم القومي';
		nid.focus();
		return false;
	}
	else if (nidval.length!=14 || !Number(nidval) || (!/^[0-9]+$/.test(nidval)) || (nidval.charAt(0)!="2" && nidval.charAt(0)!="3") || Number(nidval.slice(0,3))<260 || Number(nidval.slice(3,5))<1 || Number(nidval.slice(3,5))>12 || Number(nidval.slice(5,7))<1 || Number(nidval.slice(5,7))>31 ) {
		dnid.innerHTML = 'الرقم القومي غير صحيح';
		nid.focus();
		return false;
	}
	else {
		return true;
	}
}

function vmobile() {
	var mobile=document.getElementById("mobile");
	var dmobile=document.getElementById("dmobile");
	var mobileVal = mobile.value.trim();
	mobile.value = mobileVal;

	if (mobileVal==''){
		dmobile.innerHTML = 'برجاء ادخال رقم المحمول';
		mobile.focus();
		return false;
	}
	else if (mobileVal.length != 11 || !Number(mobileVal) || (!/^[0-9]+$/.test(mobileVal)) || (mobileVal.slice(0,3)!="010" && mobileVal.slice(0,3)!="011" && mobileVal.slice(0,3)!="012" && mobileVal.slice(0,3)!="015")) {
		dmobile.innerHTML = 'رقم المحمول غير صحيح (11 رقم يبدا بـ 01)';
		mobile.focus();
		return false;
	}
	else {
		return true;
	}
}

function vemail() {
	var email=document.getElementById("email");
	var demail=document.getElementById("demail");
	var atpos=email.value.indexOf("@");
	var dotpos=email.value.lastIndexOf(".");

    if (email.value=='') {
		demail.innerHTML = 'برجاء ادخال البريد الإلكتروني';
		email.focus();
		return false;
	}
	else if (atpos<2 || (dotpos-atpos)<=2 || dotpos>=email.value.length-2) {
		demail.innerHTML = 'البريد الإلكتروني غير صحيح';
		email.focus();
		return false;
	}
	else {
		var splChars = "\/*|,\":<> []{}?!=^+`\';()&$#%\\";
		for (var x=0; x<email.value.length; x++) {
			if (splChars.indexOf(email.value.charAt(x)) != -1){
				demail.innerHTML = 'البريد الإلكتروني غير صحيح';
				email.focus();
				return false;
			}
		}
		return true;
	}
}

function vbdate() {
	var bdate=document.getElementById("bdate");
	var dbdate=document.getElementById("dbdate");
    if (bdate.value=='') {
		dbdate.innerHTML = 'برجاء اختيار تاريخ الميلاد';
		bdate.focus();
		return false;
	}
    else {
        var dateObj = new Date(bdate.value);
        if (dateObj=='Invalid Date'){
            dbdate.innerHTML = 'تاريخ الميلاد غير صحيح';
            bdate.focus();
            return false;
        }
        else {
            return true;
        }
    }
}

function vgrad() {
	var grad=document.getElementById("grad");
	var dgrad=document.getElementById("dgrad");
	if (grad.value<0){
			dgrad.innerHTML = 'برجاء اختيار طالب/خريج';
			grad.focus();
			return false;		
		}
	else {
		return true;
	}
}


function vgender() {
	var gender=document.getElementById("gender");
	var dgender=document.getElementById("dgender");
	if (gender.value!='ذكر' && gender.value!='انثي'){
		dgender.innerHTML = 'برجاء اختيار النوع';
		gender.focus();
		return false;	
	}
	else {
		return true;
	}
}

function vgov() {
	var gov=document.getElementById("gov");
	var dgov=document.getElementById("dgov");
	
	if (gov.value<1) {
		dgov.innerHTML = 'برجاء اختيار المحافظة';
		gov.focus();
		return false;	
	}
	else {
		return true;
	}
}

function vinitative() {
	var initative=document.getElementById("initative");
	var dinitative=document.getElementById("dinitative");
	if (initative.value.length<3) {
		dinitative.innerHTML = 'برجاء ادخال اسم المبادرة';
		initative.focus();
		return false;	
	}
	else {
		return true;
	}
}

function vorg() {
	var org=document.getElementById("org");
	var dorg=document.getElementById("dorg");
	if (org.value.length<3) {
		dorg.innerHTML = 'برجاء اختيار الجهة';
		org.focus();
		return false;	
	}
	else {
		return true;
	}
}

function vuniv() {
	var univ=document.getElementById("univ");
	var duniv=document.getElementById("duniv");
	
	if (univ.value<1) { 
		duniv.innerHTML = 'برجاء ادخال الجامعة أو المعهد';
		univ.focus();
		return false;
	}
	else {
		return true;
	}
}

function vfac() {
	var fac=document.getElementById("fac");
	var dfac=document.getElementById("dfac");
	if (fac.value.length<4) {  
		dfac.innerHTML = 'برجاء ادخال الكلية';
		fac.focus();
		return false;	
	}
	else {
		return true;
	}
}

function vgradYear() {
	var gradYear=document.getElementById("gradYear");
	var dgradYear=document.getElementById("dgradYear");
	if (gradYear.value.length !=4 || isNaN(gradYear.value)) {
		dgradYear.innerHTML = 'برجاء ادخال سنة التخرج';
		gradYear.focus();
		return false;	
	}
	else {
		return true;
	}
}

function vstudyYear() {
	var studyYear=document.getElementById("studyYear");
	var dstudyYear=document.getElementById("dstudyYear");
	if (studyYear.value<0) {  
		dstudyYear.innerHTML = 'برجاء اختيار السنة الدراسية';
		studyYear.focus();
		return false;	
	}
	else {
		return true;
	}
}

function vschool() {
	var school=document.getElementById("school");
	var dschool=document.getElementById("dschool");
	if (school.value.length<4) {  
		dschool.innerHTML = 'برجاء ادخال اسم المدرسة';
		school.focus();
		return false;	
	}
	else {
		return true;
	}
}